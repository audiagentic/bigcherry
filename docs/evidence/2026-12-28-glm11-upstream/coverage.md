# RDNA3 coverage before the change, 2130.7.0

Default to upstream. Keep a local implementation where the operation is unavailable or its **total time over the steps used by the layout** is lower. Count launches for each shape and sum device times separately by layout and workload. Report opposite results at different sizes. A faster individual size alone does not decide. Confirm that the affected model does not regress before deleting a path. Never count a CPU fallback as coverage.

Read directly from the 2130.7.0 plugins. Row numbers start at zero. R means libr3d (516 rows), G means libgeneric_gfx11 (350), X means libexchange_gfx11 (11). Other numbers are libr3d-bc (78). G may win selection ahead of R. Matches below are advertised constraints on positive tensor dimensions. A candidate still needs the correct data layout, launch, output and scratch checks. A change from chain 2 to 1 or 0 matters even when the same shapes fit. The table includes already converted families to separate possible deletions from actual shim dependencies.

N = NemoChonk TP3, L = 27B long, Q = Qwen4 TP2, F = Flash-Next helpers, Gm = Glimmer TP3. Test-only paths are marked. A declared band alone does not establish its frequency. Time columns refer to 2130.7.0 only. This is the initial inventory. Pending means no isolated result at that stage. See the [decisions](README.md). K means a measurement allocated to KSR05 step 3. No 2.12 time enters the decision.

| Unit and rows | Layout or use | Upstream coverage and limits | Upstream / local time |
|---|---|---|---|
| grouped_r4d_moe_mxfp4 0,1 | N | R107 covers group-32 activation MXFP4. No fused squared ReLU with FP8 output (1). Keep the latter. | K 0 |
| grouped_r4d_router_sigmoid 3 | N | No sigmoid router with correction and top-10 scatter. R86/87 implement a different op. | No pair |
| grouped_r4d_gdp 5 | N | R51 same K128, V32–128 by 32, 1–4 Householders, prefill/verify. | 5 local faster at all 12 points. R51 adds 28,999,680 scratch bytes. |
| moe 2,4,19,20,31–33,66 | N inverse maps, Q experts and routing, F gather and W4 | R99/91 inverse maps. R109 int8, R111 W4 with int8 activation. R87 covers routing through 64, R106 BF16 expert, R89/92 gather. G226 gather only through top_k 64. R108 covers only w4a8 of seven formats for 66, excluding w4nl64a8h. Preserve shared run maps. | K 66. R99 wins 512 and 2048 only. Exclude 4 because the recording has 164 experts rather than 214. Remaining rows pending. |
| moe_iqr 18 | Q IQ4R test | G228 or R103 covers the advertised IQR sizes, including activation groups 128 and 256. Chain changes. | K |
| W4 GEMV 69 | F helper | No matching w4nl64a8h GEMV. | No pair |
| s09_gemm_m64 via m16 44 | Gm N Q L | R393 covers M 9–16, K divisible by 256. R394 broader. Chain 2 to 1. | M16 favours R393 except Gm after graph weighting. Missing 9–15. |
| s09_gemm_w2a8 45 | Gm N Q L | R380 covers group 128, K by 128 and N by 16, chain 1. R378 up to 16 and R379 above also advertise W2. | Pending |
| i8a8 14–17 | N Q group 128, Gm L group 256, Q multi | R136/137 cover int8 narrow/tiled, R134 IQ8R through 64, R141 multi through 16. Narrow and multi change chain 2 to 1. Check weight packing before using R133. | K 17. Mixed 14 and 16. R137 wins 15 at all complete sizes. Check shared weight packing. |
| bc_iqr_gemm 70,71 | L draft only | R1/2 require i8a8h and N by 128. Row 70 allows N by 16, both also advertise i8a8. Matching int8 labels alone do not permit use of non-IQR weights. | R1 wins except M2 in L. R2 wins all complete sizes. Check the weight tag across bands. |
| hc_pristine 47 | Flash-Next TP2 tests | R431 same BF16, n through 7552 by 128, hc 2–4. G221 lowrank 4–512 by 4 only. Chain differs for R431. | R431 wins. G221 loses. Global swap slows HC enter and write. Keep current order pending review. |
| attn 21,24,53 and attn_h128_gqa4 24 | L, FP8 draft | R306 BF16 GQA6 lacks dynamic prefill splitting. R146 H128 FP8 through q16 has no chain. R188 int8 GQA8 needs pitched query check for 53. | 21 mixed. 24 local wins every point. 53 local total lower. |
| attn_h128_gqa8 and gqa8w 50–53 | Gm int8 tests | R188 matches int8 GQA8 page 16, window zero or positive. No dynamic split for 50. Check pitched query and chain. | 50/51/53 favour local. R188 wins 52 overall. |
| attn_h128_gqa16 58–59 and attn_window 60,65 | Gm int8 tests and packed window | R199 int8 any window, R316 through q8, R320 causal global. No matching packed 9–63 window row 65. | 60 favours upstream overall. Preserve 65. |
| Packed readers 22–23,54–57,61–64,72–74 | L Gm Q | No matching bf16_i8 operation at the registered geometries. | No pair |
| model_bf16 and fused stores 27–30,75–77 | L N Gm Q | G345 FP8 even heads and page multiple of 16 only. No matching packed stores. | K 27 |
| s09_gdn_rec 41–43 | Q L | R119 positive q_len, R120/121 convolution variants with chain changes. | K 43, rest pending |
| had_quant_act_fp8 9,25,26,68 | N Q L F | R48 group 32, R58 and R64/65 int8. R61 only n=128 for helper 68. | K 9. Mixed 26, local faster at 256 and above. Others pending. |
| fused_quant 34–40,67 | Q L Gm F | R70/71/57/68/69/74/73 respectively, R67 for n=128 on 37. R73 needs n at least 512. R62 only n=128 for 67. Chain differences on 34,35,37,38,40. | K 35/36. 37 favours R68 in L, mixed Q. 38 upstream through 16, local from 32. Local 40 wins all graph sizes for Gm and L. Others pending. |
| grouped_r4d_nemochonk_elem_bf16 6–8,10–13 | N | R52/94/95/97/96/98 cover all except dual read 12. R96 n at most 8192. | K 6–8,11, rest pending |
| prefetch 46 and HC E4M3 48–49 | Q and shared | R60 chain 0. R432/434 cover HC, G222/224 narrower. | K 46. R432/434 near equal. Generic slower. |
| ar_entry and ar_gather_2rank/Nrank X0,7 | Q, Gm N L | R490/497 float types only, missing int8, u8 and FP8. Shared rank protocol required. | Keep under KSR13. |
| ar_oneshot_2rank_exact and WHT6 X1–3,5,6 | Q | R493 lacks f16/f32 aliases. R494/496 WHT6, R512/514 HC change chain. Never switch one rank alone. | Keep under KSR13. |
| ar_oneshot_Nrank_exact and ar_twoshot_Nrank_exact X8–10 | Gm N L | R498/486 and R489 lack f16/f32 aliases. Verify shared flags and split protocol on all ranks. No eight-card layout. | Keep under KSR13. |
| ar_ln_had_quant_i8, fused_quant and quant_act_fp8 X4 | Exchange link dependencies | R510 has the two-rank fused op. The dispatcher also links the quantiser and group helper. Replacing a row alone cannot unlink them. | Keep under KSR13. |

[Timing tables](screen.md) give both pass totals, mixed sizes and scratch. The [order audit](order.md) covers generic versus card-specific selection. These are isolated measurements. The release decision needs actual step frequencies and one paired serving comparison per affected layout, with all proposed removals together in A B B A order. Separate changes only if the layout regresses. Check changes in chaining there. Cost any extra conversion and its scratch before including a candidate.
