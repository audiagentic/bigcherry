# Portable source anchors — independent companion review

Line numbers below are original source line numbers. Excerpts prove only static source claims.

## native/libhalo/halo_moe_gemv.hip

```text
25: #include <cstdint>
26: #include <cstring>
27:
28: namespace {
29:
30: constexpr uint32_t kWave = 32, kWaves = 8, kRows = 4, kMaxK = 4096;
31:
32: struct Route {
```

```text
256: int halo_moe_w4nl_gemv(const RadArgs* a, RadStream stream, bool chain) {
257:     const char* wdt = halo_gets(a, "dtype");
258:     if (!wdt || std::strcmp(wdt, "w4nl64a8i8h")) return RAD_E_UNSUPPORTED;
259:     const RadTensor *A = halo_opt(a, 0), *As = halo_opt(a, 1), *sorted = halo_opt(a, 4),
260:                     *off = halo_opt(a, 5), *Y = halo_opt(a, 8);
261:     const RadTensor* Wc[2] = { halo_opt(a, 2), halo_opt(a, 6) };
262:     const RadTensor* Wsc[2] = { halo_opt(a, 3), halo_opt(a, 7) };
263:     if (!A || !As || !sorted || !off || !Y || !Wc[0] || !Wsc[0] || !Wc[1] || !Wsc[1]) return RAD_E_UNSUPPORTED;
264:     const long long N0 = halo_geti_or(a, "N", 0), K0 = halo_geti_or(a, "K", 0);
265:     const long long Nc[2] = { N0, halo_geti_or(a, "N_odd", N0) };
266:     const long long Kc[2] = { K0, halo_geti_or(a, "K_odd", K0) };
267:     const long long n_expert = halo_geti_or(a, "n_expert", 0), top_k = halo_geti_or(a, "top_k", 0);
268:     const long long a_group = halo_geti_or(a, "a_group", 128);
269:     if (halo_geti_or(a, "parts", 1) != 1 || halo_geti_or(a, "group", 128) != 128) return RAD_E_UNSUPPORTED;
270:     if (n_expert <= 0 || top_k <= 0 || (a_group != 128 && a_group != 256)) return RAD_E_UNSUPPORTED;
271:     long long N = 0, K = 0;
272:     for (int q = 0; q < 2; ++q) {
273:         if (Nc[q] <= 0 || Kc[q] <= 0 || Nc[q] % 16 || Kc[q] % 128 || Kc[q] % a_group) return RAD_E_UNSUPPORTED;
274:         N = Nc[q] > N ? Nc[q] : N;
275:         K = Kc[q] > K ? Kc[q] : K;
276:     }
277:     if (K > (long long)kMaxK) return RAD_E_UNSUPPORTED;
278:     if (A->dtype != RAD_I8 || As->dtype != RAD_F32 || Y->dtype != RAD_BF16 || sorted->dtype != RAD_I32 ||
279:         off->dtype != RAD_I32)
280:         return RAD_E_UNSUPPORTED;
281:     long long T = 0, M = 0, Ms = 0;
282:     const long long y_ld = halo_rows_pitch(Y, N, &T);
283:     const long long a_ld = halo_rows_pitch(A, K, &M);
284:     const long long as_ld = halo_rows_pitch(As, K / a_group, &Ms);
285:     if (y_ld < 0 || T <= 0 || a_ld < 0 || a_ld % 16 || M <= 0 || as_ld < 0 || Ms < M) return RAD_E_UNSUPPORTED;
286:     /* every expert's run at most kRows rows: one a token */
287:     if (T > (long long)kRows * top_k) return RAD_E_UNSUPPORTED;
288:     if (halo_numel(sorted) < T || halo_numel(off) < n_expert + 1) return RAD_E_UNSUPPORTED;
289:     const char* ord = halo_gets(a, "a_order");
290:     const bool a_sorted = ord && !std::strcmp(ord, "sorted");
291:     if (ord && !a_sorted && std::strcmp(ord, "token")) return RAD_E_UNSUPPORTED;
292:     if (M < (a_sorted ? T : (T + top_k - 1) / top_k) || !halo_aligned(A->data, 16)) return RAD_E_UNSUPPORTED;
293:     Lv lv;
294:     if (!lv_of(&lv)) return RAD_E_UNSUPPORTED;
295:     Cls cl[2]{};
296:     for (int q = 0; q < 2; ++q) {
297:         const long long cnt = (n_expert + 1 - q) / 2;
298:         long long wld = 0, sld = 0;
299:         if (tab_of(Wc[q], (uint32_t)HALO_DT_MOEW4, 4, cnt, Nc[q], Kc[q], &cl[q].w, &cl[q].w_s0, &wld) != RAD_OK ||
300:             tab_of(Wsc[q], RAD_F8E4M3, 8, cnt, Nc[q], Kc[q] / 64, &cl[q].s, &cl[q].s_s0, &sld) != RAD_OK ||
301:             wld % 2)
302:             return RAD_E_UNSUPPORTED;
303:         cl[q].w_ld = (uint32_t)(wld / 2);
304:         cl[q].s_ld = (uint32_t)(Kc[q] / 64);
305:         cl[q].n = (uint32_t)Nc[q];
306:         cl[q].k = (uint32_t)Kc[q];
307:     }
308:     Route R{};
309:     R.A = (const int8_t*)A->data;
310:     R.As = (const float*)As->data;
311:     R.sorted = (const int32_t*)sorted->data;
312:     R.off = (const int32_t*)off->data;
313:     R.Y = (uint16_t*)Y->data;
314:     R.T = (uint32_t)T;
315:     R.N = (uint32_t)N;
316:     R.n_expert = (uint32_t)n_expert;
317:     R.top_k = (uint32_t)top_k;
318:     R.a_ld = (uint32_t)a_ld;
319:     R.as_ld = (uint32_t)as_ld;
320:     R.y_ld = (uint32_t)y_ld;
321:     R.a_group = (uint32_t)a_group;
322:     R.a_sorted = a_sorted ? 1u : 0u;
323:     const dim3 grid((unsigned)((N + 16 * kWaves - 1) / (16 * kWaves)), (unsigned)T), block(kWaves * kWave);
324:     const int rc = chain ? HALO_EMIT(stream, moe_w4nl_gemv_kernel<r4dchain>, grid, block, 0, R, cl[0], cl[1], lv)
325:                          : HALO_EMIT(stream, moe_w4nl_gemv_kernel<HaloUnchained>, grid, block, 0, R, cl[0], cl[1], lv);
326:     if (rc != RAD_OK) return rc;
327:     return hipGetLastError() == hipSuccess ? RAD_OK : HALO_NO(RAD_E_DEVICE);
328: }
```

## native/libhalo/halo_moe_gemm_q.hip

```text
1072:
1073: /* Where the (tile, run) decode grid ends and the run-aligned prefill grid begins: an average of 1.5
1074:  * routed rows per expert (libr4d's r4d_moe_decode_band, same measurement). */
1075: inline bool moeq_decode_band(long long T, long long n_expert) { return 2 * T <= 3 * n_expert; }
1076:
1077: /* ---- the run map (libr4d's moe_blockmap_kernel and its bounds) -----------------------
```

```text
1277:     for (int q = 0; q < ncls; ++q) {
1278:         if (Nc[q] <= 0 || Kc[q] <= 0) return HALO_NO(RAD_E_SHAPE);
1279:         /* A part of every class is whole 64-column tiles, so a tile is all weight or all padding. */
1280:         if (Kc[q] % a_group || Nc[q] % (64 * parts)) return HALO_NO(RAD_E_SHAPE);
1281:         if (Nc[q] > N) N = Nc[q];
1282:         if (Kc[q] > K) K = Kc[q];
1283:     }
```

```text
1423:     /* The band: a decode step takes the (tile, run) form (the kernel's ES note) and runs of several
1424:      * rows take the prefill forms; moeq_decode_band has the crossover. */
1425:     const int form = g_moe_prefill_form;
1426:     if ((form == 0 && moeq_decode_band(T, n_expert)) || form == 2) {
1427:         /* The decode band's launches have chained forms (halo_chain.h); the prefill forms have
1428:          * none, as libr4d's. */
1429:         const bool chain = halo_geti_or(a, "chain", 0) != 0;
1430:         /* At most four rows an expert under w4nl64a8i8h, the GEMV (halo_moe_gemv.hip), which
1431:          * stages no 16-row tile for each row. */
1432:         if constexpr (W4 == 2)
1433:             if (form == 0 && g_moe_down_dec_pin == 0 && ncls == 2) {
1434:                 const int grc = halo_moe_w4nl_gemv(a, stream, chain);
1435:                 if (grc != RAD_E_UNSUPPORTED) return grc;
1436:             }
1437:         /* The sorted operand's decode kernel: one block a run tile, G column tiles of output. */
1438:         const bool dn_dec = a_sorted && parts == 1 && n_expert <= (long long)kMaxExpert;
1439:         const long long g2 = moeq_down_dec_g(T);
1440:         if (!dn_dec && g_moe_down_dec_pin > 0) return HALO_NO(RAD_E_UNSUPPORTED);
1441:         if (dn_dec && g2 > 0) {
1442:             const unsigned slots  = (unsigned)((T < n_expert ? T : n_expert) + (T + 15) / 16);
```

## native/libhalo/CMakeLists.txt

```text
1: # libhalo serves the gfx11 family (RDNA 3 and 3.5), declared here and nowhere else, with the same
2: # target rule as libr3d. Its kernels rely on wave32 and the gfx11 WMMA fragment layouts, which every
3: # gfx11 part shares (the wave32 A/B fragment is the whole 16-wide k run; see halo_wmma.h); built for
4: # other generations they would compute garbage. Validated on gfx1151 (Strix Halo), gfx1100 (Navi 31)
5: # and, by community report, gfx1152; gfx1101/1102/1103 are expected to work but are untested.
6: # RAD_GPU_TARGETS must name the card (or gfx11-generic): a code object is picked by exact target.
7: #
8: # A build targeting other cards skips libhalo. The engine then has no device kernel library for that
9: # card and refuses ops only a reference library implements, unless
10: # --debug-accept-reference-kernels is passed (spec §17). The supported fix is a kernel library for
11: # that card.
12: #
13: # Built in radiance's tree, or standalone against an installed radiance
14: # (`cmake -S libhalo -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`, naming the HIP compiler as for
15: # the tree); see cmake/RadAddPlugin.cmake.
16: #
17: # Declaration (schemas, rows, layouts) is shared with libr4d by design -- see libhalo/README.md.
18: # Kernel units land family by family in HALO_UNITS; until one does, halo_stubs.cpp answers its rows
19: # with RAD_E_UNSUPPORTED so the library loads and the gap is reported by name.
20: if(NOT COMMAND rad_add_plugin)
21:   cmake_minimum_required(VERSION 3.21)
22:   project(libhalo LANGUAGES CXX HIP)
23:   find_package(radiance REQUIRED)
24:   rad_plugin_defaults()
25: endif()
26:
27: rad_plugin_gpu_targets(HALO_GPU_TARGETS "^gfx11")
28: if(NOT HALO_GPU_TARGETS)
29:   message(STATUS
30:     "libhalo: gfx11 (RDNA 3 / 3.5) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
31:   return()
32: endif()
```

## native/libhalo/halo_rows.cpp

```text
10157: { "moe_gemm_w4a8i8", "moe_gemm_q", "moe",
10158:   "moe_gemm_w4a8 against an INT8 activation: the same stored planes and kernel, the int8 codes "
10159:   "staged to f16 at the scale the E4M3 activation's expansion leaves, so the fold is unchanged",
10160:   "as moe_gemm_w4a8, with the activation's scale per 128 of K",
10161:   "i8 activation with an f32 scale per (row, 128 of K), bf16 out. dtype w4a8i8: symmetric int4 "
10162:   "(codes -8..7) with a bf16 scale per (row, 128 of K); w4a8i8h the same plane rotated by a "
10163:   "128-wide Hadamard along K, against had_quant_act_i8g; w4nl64a8i8h and w4nl32a8i8h the rotated "
10164:   "plane with codes indexing libquant's w4nl levels (each level exact, where libr4d reads the "
10165:   "nearest of one int8 set) and an E4M3 scale per (row, 64 or 32 of K) under a fixed 2^-13",
10166:   RAD_DOMAIN_DEVICE, HALO_PRIO_ONLY,
10167:   ROW(cMoeGemmW4I8), NOTUNE,
10168:   nullptr, nullptr, halo_rad_moe_gemm_w4a8i8, halo_rad_moe_gemm_w4a8_scratch,
10169:   halo_rad_layout_moe_w4, halo_rad_relayout_moe_w4, nullptr, halo_rad_unrelayout_moe_w4 },
```

## native/libhalo/halo_args.h

```text
279: static constexpr float kW4nlTable[16] = { 1.125f, 3.25f, 5.5f, 8.0f, 11.0f, 14.0f, 18.0f, 22.0f,
280:                                           -1.125f, -3.25f, -5.5f, -8.0f, -11.0f, -14.0f, -18.0f,
281:                                           -22.0f };
```

## native/libr4d/r4d_moe.hip

```text
1862: void moe_down_dec_kernel(R4D_MOEDD_PARAMS) {
1863:     if (CH::on) r4d_chain_wait();
1864:     moe_down_dec_body<W4, I8>(Aq, As, c_even, c_odd, c_2, c_3, off, Y, T, N, n_expert, G, a_ld,
1865:                               as_ld, y_ld, mode, tab);
1866:     if (CH::on) r4d_chain_done();
1867: }
1868: #undef R4D_MOEDD_PARAMS
1869:
1870: /* One or a few routed rows at I4 with BF16 scales per 128 K (signed or a 16-entry codebook).
1871:  * A block owns one sorted row and 64 columns;
1872:  * the two halves of each wave read the same activation row and their own eight K bytes directly
1873:  * into WMMA registers. Fragment-tiled weights are coalesced 128-bit loads, spent four times, so no
1874:  * retiling, LDS staging, run scan or workgroup barrier is needed. Only accumulator row zero is
1875:  * folded/stored. Keep the same eight WMMAs per group and raw * activation_scale * weight_scale
1876:  * order as the tiled kernels; the discarded padded rows cannot affect that row.
1877:  *
1878:  * Sorted rows are resolved independently, so singleton, repeated and empty expert runs, both
1879:  * activation orders, parity/mod4 classes and dropped slots all retain their ordinary meaning. */
1880: template <bool I8 = false>
1881: __global__ __launch_bounds__(4 * kWave) void moe_w4_rows_kernel(
1882:     const uint8_t* __restrict__ Aq, const float* __restrict__ As,
1883:     const MoeCls c_even, const MoeCls c_odd, const MoeCls c_2, const MoeCls c_3,
1884:     const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
1885:     uint16_t* __restrict__ Y, uint32_t T, uint32_t N, uint32_t n_expert, uint32_t top_k,
1886:     uint32_t a_ld, uint32_t as_ld, uint32_t y_ld, uint32_t mode, const MoeTab tab) {
1887:     const uint32_t row = blockIdx.x, n0 = blockIdx.y * 64u;
1888:     const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
1889:     if (row >= T || n0 >= N) return;
1890:     if (row >= (uint32_t)off[n_expert]) {
1891:         if (tid < 64 && n0 + tid < N) Y[(size_t)row * y_ld + n0 + tid] = 0;
1892:         return;
1893:     }
1894:     uint32_t lo = 0, hi = n_expert;
1895:     while (lo + 1 < hi) {
1896:         const uint32_t mid = (lo + hi) / 2;
1897:         if ((uint32_t)off[mid] <= row) lo = mid;
1898:         else hi = mid;
1899:     }
1900:     const uint32_t e = (uint32_t)__builtin_amdgcn_readfirstlane((int)lo);
1901:     const uint32_t cshift = (mode >> 1) & 3u, parts = mode >> 8, ash = (mode >> 3) & 1u;
1902:     const uint32_t cls = e & ((1u << cshift) - 1u);
1903:     const MoeCls& C = cls == 0 ? c_even : cls == 1 ? c_odd : cls == 2 ? c_2 : c_3;
1904:     const uint32_t fy = N / parts, fc = C.n / parts;
1905:     const uint32_t part = n0 / fy, j0 = n0 - part * fy;
1906:     if (j0 >= fc) {
1907:         if (tid < 64 && n0 + tid < N) Y[(size_t)row * y_ld + n0 + tid] = 0;
1908:         return;
1909:     }
1910:     const uint32_t arow = (mode & 1u) ? row : (uint32_t)sorted[row] / top_k;
1911:     const uint32_t col = wave * 16 + frag_c(lane), wn0 = part * fc + j0;
1912:     const uint32_t nt = (uint32_t)__builtin_amdgcn_readfirstlane((int)(wn0 / 16 + wave));
```

```text
2876:     const long long parts = r4d_geti_or(a, "parts", 1);
2877:     const long long n_expert = r4d_geti_or(a, "n_expert", 0);
2878:     const long long top_k = r4d_geti_or(a, "top_k", 0);
2879:     const long long group = r4d_geti_or(a, "group", kBlock);
2880:     if (parts <= 0 || n_expert <= 0 || top_k <= 0) return R4D_NO(RAD_E_SHAPE);
2881:     if (group != (long long)kBlock) return R4D_NO(RAD_E_SHAPE);
2882:     /* `a_group`: the K one activation scale covers, 128 or, for an int8 activation quantised as
2883:      * IQ8R's are, 256 (two of the kernel's K blocks under one scale). */
2884:     const long long a_group = r4d_geti_or(a, "a_group", kBlock);
2885:     if (a_group != (long long)kBlock && !(I8 && a_group == 2 * (long long)kBlock))
2886:         return R4D_NO(RAD_E_UNSUPPORTED);
2887:     long long N = 0, K = 0;
2888:     for (int q = 0; q < ncls; ++q) {
2889:         if (Nc[q] <= 0 || Kc[q] <= 0) return R4D_NO(RAD_E_SHAPE);
2890:         /* A part of every class is whole 64-column tiles, so a tile is all weight or all padding. */
2891:         if (Kc[q] % a_group || Nc[q] % (64 * parts)) return R4D_NO(RAD_E_SHAPE);
2892:         if (Nc[q] > N) N = Nc[q];
2893:         if (Kc[q] > K) K = Kc[q];
2894:     }
2895:     if (Aq->dtype != (I8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3) || As->dtype != RAD_F32 ||
2896:         Y->dtype != RAD_BF16)
2897:         return R4D_NO(RAD_E_DTYPE);
2898:     if (sorted->dtype != RAD_I32 || off->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
```

```text
2918:     /* The code table, from the dtype the layout hook accepted: w4nla8h's levels, w5nl64a8h's
2919:      * magnitudes, w6nl64a8h's lower sixteen magnitudes, or two's complement for w4a8 and w4a8h. */
2920:     const char* wdt = r4d_gets(a, "dtype");
2921:     const uint32_t* tab = I8 ? kW4IntPermI8
2922:                         : W4 == 5 ? kW6nlMagPerm
2923:                         : W4 == 4 ? kW5nlMagPerm
2924:                         : (W4 && wdt && (!std::strcmp(wdt, "w4nla8h") ||
2925:                                          !std::strcmp(wdt, "w4nl64a8h") ||
2926:                                          !std::strcmp(wdt, "w4nl32a8h"))) ? kW4nlPerm : kW4IntPerm;
```

```text
2990:     const MoeCls& ce = cl[0];
2991:     const MoeCls& co = cl[1];
2992:     const MoeCls& c2 = cl[2];
2993:     const MoeCls& c3 = cl[3];
2994:     const uint32_t cshift = ncls == 4 ? 2u : 1u;
2995:     if (parts > 0xFFFFFF) return R4D_NO(RAD_E_SHAPE);
2996:     const uint32_t mode = (a_sorted ? 1u : 0u) | (cshift << 1) |
2997:                           (a_group != (long long)kBlock ? 8u : 0u) | ((uint32_t)parts << 8);
2998:     MoeTab tabv{};
2999:     for (int i = 0; i < 4; ++i) tabv.v[i] = tab[i];
3000:
3001:     /* The one-token per-128-scale I4 path needs no LDS tile or run scan. Pins select the original
3002:      * forms, which are also its byte-for-byte regression oracle. Larger row counts retain the
3003:      * existing decode/prefill bands; a small row count alone is not evidence of their crossover. */
3004:     if constexpr (W4 == 1) {
3005:         if (T <= top_k && T <= 32 && g_moe_prefill_form == 0 &&
3006:             g_moe_down_dec_pin == 0 && g_moe_fk_pin == 0) {
3007:             emit_rc = R4D_EMIT(stream, (moe_w4_rows_kernel<I8>),
3008:                                dim3((unsigned)T, (unsigned)(N / 64)), dim3(4 * kWave), 0,
3009:                                (const uint8_t*)Aq->data, (const float*)As->data, ce, co, c2, c3,
3010:                                (const int32_t*)sorted->data, (const int32_t*)off->data,
3011:                                (uint16_t*)Y->data, (uint32_t)T, (uint32_t)N,
3012:                                (uint32_t)n_expert, (uint32_t)top_k,
3013:                                (uint32_t)a_ld, (uint32_t)as_ld, (uint32_t)y_ld, mode, tabv);
3014:             if (emit_rc != RAD_OK) return emit_rc;
3015:             R4D_MOE_CHK();
3016:             return RAD_OK;
3017:         }
```

```text
3229: /* The four-bit forms (an E4M3 scale per 64 or 32 of K for w4nl64a8h / w4nl32a8h, else a bf16
3230:  * scale per 128), the five-bit w5nl64a8h and the six-bit w6nl64a8h. */
3231: extern "C" int r4d_rad_moe_gemm_q(const RadArgs* a, RadStream stream) {
3232:     return moe_gemm_launch<0>(a, stream);
3233: }
3234:
3235: extern "C" int r4d_rad_moe_gemm_w4a8(const RadArgs* a, RadStream stream) {
3236:     const char* wdt = r4d_gets(a, "dtype");
3237:     if (wdt && !std::strcmp(wdt, "w4nl64a8h")) return moe_gemm_launch<2>(a, stream);
3238:     if (wdt && !std::strcmp(wdt, "w4nl32a8h")) return moe_gemm_launch<3>(a, stream);
3239:     if (wdt && !std::strcmp(wdt, "w5nl64a8h")) return moe_gemm_launch<4>(a, stream);
3240:     if (wdt && !std::strcmp(wdt, "w6nl64a8h")) return moe_gemm_launch<5>(a, stream);
3241:     return moe_gemm_launch<1>(a, stream);
3242: }
3243:
3244: /* The int8 activation's rows. `i8a8` and `i8a8h`: int8 experts, row-major codes with a bf16 scale
3245:  * per (row, 128 of K). The four-bit experts keep their stored planes: `w4a8i8` and `w4a8i8h` the
```

## legacy/engines/radiance/components/moe-remote/moe_remote_gpu.h

```text
51:     GemvChoice select_gemv(bool requested, uint32_t k0, uint32_t k1,
52:                            uint32_t group, GemvVariant variant) const {
53:         using namespace gemv_geometry;
54:         Capabilities caps{block_lds_bytes_, 0u, 0u, 0u, false,
55:                           moe_ && moe_->launch};
56:         if (requested) {
57:             const void* kernel = gemv_function<TOKEN>(variant);
58:             const Geometry layout = required_lds_bytes(variant, std::max(k0, k1), group);
59:             if (kernel && std::holds_alternative<LdsLayout>(layout)) {
60:                 const uint32_t dynamic_bytes = std::get<LdsLayout>(layout).dynamic_bytes;
61:                 hipFuncAttributes attrs{};
62:                 if (hipFuncGetAttributes(&attrs, kernel) == hipSuccess &&
63:                     attrs.sharedSizeBytes <= std::numeric_limits<uint32_t>::max()) {
64:                     // Opt-in is not assumed: only the reported normal block
65:                     // reservation is offered to the geometry selector.
66:                     caps.kernel_static_bytes = (uint32_t)attrs.sharedSizeBytes;
67:                     caps.kernel_dynamic_lds_limit =
68:                         attrs.maxDynamicSharedSizeBytes > 0
69:                         ? (uint32_t)attrs.maxDynamicSharedSizeBytes : block_lds_bytes_;
70:                     int active = 0;
71:                     if (dynamic_bytes <= caps.kernel_dynamic_lds_limit &&
72:                         (uint64_t)dynamic_bytes + attrs.sharedSizeBytes <= block_lds_bytes_ &&
73:                         hipOccupancyMaxActiveBlocksPerMultiprocessor(
74:                             &active, kernel, 256, dynamic_bytes) == hipSuccess) {
75:                         caps.kernel_available = true;
76:                         caps.active_blocks_per_cu = (uint32_t)std::max(active, 0);
77:                     }
78:                 }
79:             }
80:         }
81:         return choose_stage(requested, variant, k0, k1, group, caps);
82:     }
83:
84:     template <bool TOKEN>
85:     GemvChoice select_gemv(bool requested, uint32_t k0, uint32_t k1,
86:                            uint32_t group) const {
87:         const auto preferences = gemv_geometry::Preferences{
88:             weight_format_ == MOE_FMT_FP8_E4M3_BLOCK,
89:             r3_serving::settings().gemv_w4h2, gemv_mr_,
90:             gemv_h2_ > 0 ? (uint32_t)gemv_h2_ : 0u, gemv_wide_};
91:         return select_gemv<TOKEN>(requested, k0, k1, group,
92:             gemv_geometry::preferred_variant(preferences, k0, k1));
93:     }
```

```text
867:             const bool gemv = gemv_ && (lane_is_small(lane, lane_shape_.slots) || rows <= gemv_large_rows_);
868:             /* R3_MOE_WORKER_ROWS_SMALL (RAD06): the few-rows kernel on the small (decode) lane too. A decode request's 8 rows
869:              * send ~2.4 routes to each distinct expert (the hot experts are owned by the helpers), and the per-route GEMV
870:              * reads that expert's weights once a route; here they are read once for all the expert's rows. Read each
871:              * call so a replay sweep can compare; the rows accumulate in a different order, so it is not bit-exact. */
872:             const bool rows_small = r3_serving::settings().rows_small &&
873:                                     lane_is_small(lane, lane_shape_.slots) && rows <= 16u;
874:             const bool rowk = (rows_ && !lane_is_small(lane, lane_shape_.slots)) || rows_small;
875:             // Resolve BOTH projection stages before any output writer executes.
876:             // A post-launch fallback could overwrite a partially written result.
877:             GemvChoice gu_choice = gemv_geometry::GenericGemm{gemv_geometry::Reason::KernelUnavailable};
878:             GemvChoice dn_choice = gemv_geometry::GenericGemm{gemv_geometry::Reason::KernelUnavailable};
879:             if (!rowk) {
880:                 gu_choice = select_gemv<true>(gemv, (uint32_t)shape_.hidden,
881:                                               (uint32_t)shape_.hidden, (uint32_t)shape_.act_group);
882:                 dn_choice = select_gemv<false>(gemv, (uint32_t)w0, (uint32_t)w1,
883:                                                (uint32_t)shape_.act_group);
884:                 if (const auto* failure = std::get_if<gemv_geometry::Refuse>(&gu_choice)) {
885:                     std::fprintf(stderr, "r3_moe_worker: gate/up K=%u refused before launch (reason=%u)\n",
886:                                  shape_.hidden, (unsigned)failure->reason);
887:                     return -ENOTSUP;
888:                 }
889:                 if (const auto* failure = std::get_if<gemv_geometry::Refuse>(&dn_choice)) {
890:                     std::fprintf(stderr, "r3_moe_worker: down K=%lld refused before launch (reason=%u)\n",
891:                                  (long long)mid_w(), (unsigned)failure->reason);
892:                     return -ENOTSUP;
893:                 }
894:             }
895:             // Accurate W4 rows only. The historical inaccurate fp16-scaled
896:             // path is absent from production; unsupported tile geometry fails
897:             // closed instead of quietly restoring the precision regression.
898:             const bool w4_rows = rowk && weight_format_ == MOE_FMT_W4NL64;
899:             const bool accurate_geometry =
900:                 shape_.hidden % kOutputLaneK == 0 &&
901:                 w0 > 0 && w1 > 0 && w0 <= mid_w() && w1 <= mid_w() &&
902:                 w0 % kOutputLaneK == 0 && w1 % kOutputLaneK == 0 &&
903:                 mid_w() % kOutputLaneK == 0;
904:             if (w4_rows && !accurate_geometry) {
905:                 std::fprintf(stderr, "r3_moe_worker: accurate W4 rows need complete K128 groups\n");
906:                 return -EINVAL;
907:             }
```

## legacy/engines/radiance/components/moe-remote/worker_lanes.h

```text
245:     void run_small(uint32_t lane) {
246:         worker_cpu::place_this_thread(cfg_.cpu_set_auto);   /* PWR03: small lanes only (worker_cpu.h) */
247:         using namespace r3::moe_shm;
248:         const uint32_t rows = classes_.rows[lane_class(lane, h_->slot_count)];
249:         uint32_t next = 1, done_seen = 0;
250:         auto queue_one = [&]() -> bool {
251:             if (next == 0) {
252:                 std::fprintf(stderr, "r3_moe_worker: lane %u sequence space exhausted\n", lane);
253:                 return false;
254:             }
255:             if (const int rc = gpu_.enqueue_lane(map_, dev_map_, lane, next, rows, (next & 63u) == 0); rc != 0) {
256:                 std::fprintf(stderr, "r3_moe_worker: lane %u enqueue seq %u failed rc=%d\n", lane, next, rc);
257:                 return false;
```

## legacy/engines/radiance/components/moe-remote/moe_lane_gemm.h

```text
28: __device__ __forceinline__ float gemv_e4m3_fast(uint32_t b) {
29:     return __uint_as_float(((b << 20) & 0x07F00000u) | ((b << 24) & 0x80000000u)) * 0x1p120f;
30: }
31:
32: __constant__ float kGemvW4nl[16] = { 1.125f, 3.25f, 5.5f, 8.0f, 11.0f, 14.0f, 18.0f, 22.0f,
33:                                      -1.125f, -3.25f, -5.5f, -8.0f, -11.0f, -14.0f, -18.0f, -22.0f };
34:
35: constexpr uint32_t kGemvTile = 64;        /* outputs a block */
36: // Dynamic LDS row view: each block uses its own class K as the row stride.
37: template <typename T> struct GemvLdsRows {
```

```text
378: __global__ __launch_bounds__(256) void lane_moe_gemv_w4h2(
379:     const uint8_t* aq, const float* as, const int32_t* sorted, const int32_t* off, uint32_t top_k,
380:     void* const* code0, void* const* scale0, void* const* code1, void* const* scale1,
381:     uint32_t n0, uint32_t n1, uint32_t k0, uint32_t k1, uint32_t a_stride, uint32_t out_stride, uint16_t* out,
382:     uint32_t part_pitch, LaneShape shape) {
383:     using namespace r3::moe_shm;
384:     const uint32_t r = blockIdx.x;
385:     if (r >= (uint32_t)off[shape.experts]) return;
386:     extern __shared__ __align__(16) unsigned char gemv_lds[];
387:     __shared__ uint32_t sh_e;
388:     if (threadIdx.x == 0) {
389:         uint32_t lo = 0, hi = shape.experts;
390:         while (hi - lo > 1) { const uint32_t mid = (lo + hi) / 2; if ((uint32_t)off[mid] <= r) lo = mid; else hi = mid; }
391:         sh_e = lo;
392:     }
393:     __syncthreads();
394:     const uint32_t e = sh_e, cls = e & 1u, ix = e >> 1;
395:     const uint32_t N = cls ? n1 : n0, K = cls ? k1 : k0;
396:     const uint32_t n_base = blockIdx.y * kGemvTile;
397:     if (n_base >= N || (K & 63u)) return;
398:     uint16_t* a = reinterpret_cast<uint16_t*>(gemv_lds);
399:     float* asc = reinterpret_cast<float*>(gemv_lds + (uint64_t)K * sizeof(uint16_t));
400:     const uint32_t arow = TOKEN ? (uint32_t)sorted[r] / top_k : r;
401:     const uint8_t* ar = aq + (uint64_t)arow * a_stride;
402:     const float* asr = as + (uint64_t)arow * (a_stride / 128u);
403:     for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
404:         const uint32_t h = (((uint32_t)ar[k] & 0x7Fu) << 7) | (((uint32_t)ar[k] & 0x80u) << 8);
405:         a[k] = __builtin_bit_cast(uint16_t, (_Float16)(__builtin_bit_cast(_Float16, (uint16_t)h) * (_Float16)256.0f));
406:     }
407:     for (uint32_t g = threadIdx.x; g < K / 128u; g += blockDim.x) asc[g] = asr[g];
408:     __syncthreads();
409:
410:     const uint8_t* codes = static_cast<const uint8_t*>(cls ? code1[ix] : code0[ix]);
411:     const uint8_t* scales = static_cast<const uint8_t*>(cls ? scale1[ix] : scale0[ix]);
412:     if (!codes || !scales) return;
413:     const uint32_t lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, waves = blockDim.x / warpSize;
414:     const uint32_t k32 = K / 32u;                 /* sixteen-byte groups of 32 codes in a row */
415:     constexpr uint32_t U = 4;
416:     const uint4* a4 = reinterpret_cast<const uint4*>(a);   /* eight f16 activations a uint4 */
417:     for (uint32_t j = wave; j < kGemvTile; j += waves) {
418:         const uint32_t n = n_base + j;
419:         if (n >= N) break;
420:         const uint4* crow = reinterpret_cast<const uint4*>(codes + (uint64_t)n * (K / 2u));
421:         const uint8_t* srow = scales + (uint64_t)n * (K / 64u);
422:         float acc = 0.0f;
423:         for (uint32_t d0 = lane; d0 < k32; d0 += U * warpSize) {
424:             uint4 v[U];
425: #pragma unroll
426:             for (uint32_t u = 0; u < U; ++u) {
427:                 const uint32_t d = d0 + u * warpSize;
428:                 v[u] = d < k32 ? crow[d] : make_uint4(0u, 0u, 0u, 0u);
429:             }
430: #pragma unroll
431:             for (uint32_t u = 0; u < U; ++u) {
432:                 const uint32_t d = d0 + u * warpSize;
433:                 if (d >= k32) break;
434:                 const uint32_t ws[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
435:                 float part = 0.0f;
436: #pragma unroll
437:                 for (uint32_t q = 0; q < 4; ++q) {        /* dword q: elements 32d + 8q .. +7 */
438:                     const uint4 x = a4[4u * d + q];       /* activations e0..e7 as four half2 */
439:                     h2v w01, w23, w45, w67;
440:                     w4nl_to_h2x2(ws[q] & 0x0F0F0F0Fu, &w01, &w23);
441:                     w4nl_to_h2x2((ws[q] >> 4) & 0x0F0F0F0Fu, &w45, &w67);
442:                     part = __builtin_amdgcn_fdot2(w01, __builtin_bit_cast(h2v, x.x), part, false);
443:                     part = __builtin_amdgcn_fdot2(w23, __builtin_bit_cast(h2v, x.y), part, false);
444:                     part = __builtin_amdgcn_fdot2(w45, __builtin_bit_cast(h2v, x.z), part, false);
445:                     part = __builtin_amdgcn_fdot2(w67, __builtin_bit_cast(h2v, x.w), part, false);
446:                 }
447:                 acc += part * (gemv_e4m3_fast(srow[(32u * d) / 64u]) * asc[(32u * d) / 128u]);
448:             }
449:         }
450:         for (uint32_t o = warpSize / 2; o; o >>= 1) acc += __shfl_down(acc, o);
451:         if (lane == 0) {
452:             uint32_t u = __float_as_uint(acc * 0x1p-13f);
453:             u += 0x7fffu + ((u >> 16) & 1u);
454:             const uint32_t col = TOKEN && part_pitch && n >= N / 2 ? n - N / 2 + part_pitch : n;
455:             out[(uint64_t)r * out_stride + col] = (uint16_t)(u >> 16);
456:         }
457:     }
458: }
```

## legacy/engines/radiance/components/moe-remote/component.toml

```text
125: [setting.R3_MOE_WORKER_GEMV_W4H2]
126: default = "1"
127: status = "validated"
128: evidence = ["docs/evidence/RAD23/R3_MOE_WORKER_GEMV_W4H2.run.json"]
129: summary = "RAD14: the W4 (w4nl64) decode GEMV rebuilt like the FP8 one (sixteen-byte loads, byte-permute level lookup, v_dot2_f32_f16). In October it was measured only on the <=8-row small lane, where it is off the Flash-Next critical path (4-row kernel 101 -> 77 us, no end-to-end change). Paired with R3_MOE_WORKER_GEMV_LARGE_ROWS=32, so 9-32-row multi-stream decode steps (6 streams x MTP 3 = 24 rows) leave the grouped GEMM for it: XTX expert step 470 -> 262 us a layer, flashnext-4gpu decode step 1 stream 26.8 -> 24.5 ms, 4 streams 47.8 -> 41.3, 6 streams 55.9 -> 46.6 ms (engine decode ~282 -> 330-342 tok/s; 2026-11-01). The Flash-Next launcher sets both; KLD passed (mean 0.0598 vs 0.0660 control). Validated by a single-variable capture (GEMV_LARGE_ROWS=32 in both arms, 2 pairs): decode step 1/2/4/6 streams -6/-7/-16/-14%."
130: activation = "r3_moe_worker: R3_MOE_WORKER_GEMV_W4H2 on"
131: manifest = "/spec/processes/helper_common/gemv/w4h2"
```

## legacy/engines/radiance/components/libr3/native/r4d_moe.hip.rw

```text
277: @@ find 1
278: static int g_moe_down_tile_pin = 0;
279: @@ replace
280: static int g_moe_down_tile_pin = 0;
281: /* Runs of this many rows or more take 64-row slices and the MT=4 tile (see native/r4d_moe.hip.rw); 0 = off. */
282: static int g_moe_long_rows = 0;
283: @@ end
284:
285: @@ find 1
286: extern "C" void r4d_moe_gemm_pin_down_tile(int pin) { g_moe_down_tile_pin = pin; }
287: @@ replace
288: extern "C" void r4d_moe_gemm_pin_down_tile(int pin) { g_moe_down_tile_pin = pin; }
289: extern "C" void r4d_moe_gemm_pin_long_rows(int rows) { g_moe_long_rows = rows; }
290: @@ end
291:
292: @@ find 1
293:     return r4d_blockmap_bytes(r4d_blockmap_cap(T, n_expert, kPrefillRows));
294: @@ replace
295:     return r4d_blockmap_bytes(r4d_blockmap_cap(T, n_expert, kPrefillRows)) +
296:            (g_moe_long_rows > 0 ? r4d_blockmap_bytes(r4d_blockmap_cap(T, n_expert, 2 * kPrefillRows)) : 0);
297: @@ end
298:
299: @@ find 1
300:             emit_rc = R4D_EMIT(stream, moe_blockmap_kernel<R4dUnchained>, dim3(1), dim3(256), 0,
301:                                (const int32_t*)off->data, (uint32_t)n_expert, (uint32_t)T,
302:                                (uint32_t)dfm, (uint32_t)dcap, map);
303:             if (emit_rc != RAD_OK) return emit_rc;
304:             /* Every aligned instantiation uses UW and issues its first pass at the map read (see
305: @@ replace
306:             /* The long-run split is the 8-wave 128-column form only (the helper's); the second map follows the first. */
307:             const long long cap_l = r4d_blockmap_cap(T, n_expert, 2 * kPrefillRows);
308:             const bool long_split = !I8 && g_moe_long_rows > 0 && wide_n && !dn_wide &&
309:                 a->scratch_bytes >= r4d_blockmap_bytes(cap) + r4d_blockmap_bytes(cap_l);
310:             uint32_t* map_l = map + (1 + 2 * cap);
311:             emit_rc = R4D_EMIT(stream, moe_blockmap_kernel<R4dUnchained>, dim3(1), dim3(256), 0,
312:                                (const int32_t*)off->data, (uint32_t)n_expert, (uint32_t)T,
313:                                (uint32_t)dfm, (uint32_t)dcap,
314:                                0u, long_split ? (uint32_t)g_moe_long_rows : 0xffffffffu, 1u, map);
315:             if (emit_rc != RAD_OK) return emit_rc;
316:             if (long_split) {
317:                 emit_rc = R4D_EMIT(stream, moe_blockmap_kernel<R4dUnchained>, dim3(1), dim3(256), 0,
318:                                    (const int32_t*)off->data, (uint32_t)n_expert, (uint32_t)T,
319:                                    (uint32_t)(2 * kPrefillRows), (uint32_t)cap_l,
320:                                    (uint32_t)g_moe_long_rows, 0xffffffffu, 0u, map_l);
```
