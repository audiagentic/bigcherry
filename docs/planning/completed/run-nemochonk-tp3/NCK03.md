---
id: NCK03
order: 0
plan: run-nemochonk-tp3
state: superseded
created-at: '2026-12-20T09:24:41.041722+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: L
---

# gfx1100 mistrallarge5 rows without attention: GDP, MXFP4 MoE, wide residual

## Description

Port to libr3d-bc the mistrallarge5 ops an attention-free XTX rank runs: GDP update and chunk, MXFP4 latent-MoE decode and prefill, `relu2_clamped`, `wres_read`/`wres_write`, routing and the IQ8R GEMM shapes, and carry upstream #1426. No sparse attention or FP8 indexer on gfx1100. Design: [docs/design/nemochonk-nano-tp3-attention-rank.md](../../../design/nemochonk-nano-tp3-attention-rank.md) section 8.

## Steps

1. Reconcile NCK01 and the tag inventory in Notes. Check #1426 group 32 and E8M0 zero handling in libr3d and carry fixes only where missing.
2. Cover GDP update, verify and chunk at 12 and 10 XTX heads, plus intermediate or balanced shapes before timing them.
3. Verify dense 6144 and 4864 rows and shared 2048 and 1536, including group boundaries, projections, wide residual and MTP.
4. Check MXFP4 latent 768 to 4096 and back, clamped squared ReLU, top-10 sigmoid routing, IQ8R and head spans.
5. Run the harness against libref at M=1,4,16 and prefill tiles. Record spills, dispatch and timing.

## Detailed Solution & Technical Design

Attention, sparse indexer and KV stay on R9700. For 10 XTX heads the v2.11.0 geometry in arch/mistrallarge5/rad_block_gdp.h:97–103,235–242 gives the following shapes.

| op | XTX local shape |
|---|---|
| GDP input | K 3072, N 7680 = 10 × (128 + 3×128 + 3×64 + 64) |
| GDP beta/decay | K 3072, N 40 |
| GDP output | K 640, N 3072, 128-wide scale groups only |
| Dense and shared | 4864 and 1536 rows |
| Experts | 768 to 4096 and back, MXFP4 with activation group 32 |
| LM head | aligned vocabulary span |

Twelve heads give K=768 for GDP output and support groups 128 and 256. Reject 9 and 11 heads for current rotated group 128. Do not split rotation groups. Compare the upstream libr3d grouped kernel with libref before deciding which additional libr3d-bc rows are needed.

## Code Samples & Guidance

Unit cases for the harness:

```text
op                 M      shape                         check
moe_gemm_mxfp4a8   1,4,16 latent 768, hid 4096, a_group 32  rel_l2 vs libref < 2e-3; a_group 64/128 unchanged
gdp_update         1,4    10 heads, K128 V64, H=3          state and output vs libref
gdp_chunk          2048   10 heads                         equals 2048 gdp_update steps
relu2_clamped      any    limit 16                         bit-identical to libref
wres_read/write    any    3 streams x 3072                 bit-identical
```

## Files

engines/radiance/components/libr3d-bc/ (new rows, EXPECTED_ROWS); engines/radiance/patches/<next>_mxfp4a8_a_group/; tools/tests/patch.

## Validation

Every op in the table selects a libr3d-bc row in a TP3 graph with no libref fallback; the unit cases pass under the lease.

## Effort & Risk

Large. Risk: GDP chunk at 10 heads spills on gfx1100; fall back to 8/8/8 GDP heads (also valid in rad0018's lk/lv) if so.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md: anchored `patch.py`, one anchor per hunk, explicit already-applied no-op, `SUMMARY.md` metadata matching `patch.toml`, new package `state = "untested"`.
- libr3d-bc README: new rows are class A, listed in `EXPECTED_ROWS`, not engine-qualified until the gfx1100 harness passes.
- docs/design/radiance-libr3-row-disposition.md gets a line for each new row in the same PR.
- Unit harness under the GPU lease only; no serving A/B here.

## Acceptance Criteria

All attention-free XTX ops of mistrallarge5 run on libr3d-bc rows that pass the unit harness, with #1426 carried.

## Notes

2026-12-20 planned from analysis only.

2026-12-21 gfx1100 row families from the v2.11.0 tag (no row in libr3d, libhalo, libgeneric or libr3d-bc/libgeneric-gfx11 builds), rough sizes: (1) wide residual: wres_read, wres_write, wres_read_had_quant_i8g (+ _dual), ar_wres_write, ar_wres_write_read_had_quant_i8g, ar_gather_rmsnorm_had_quant_i8g: 7 rows, M to L; our hc rows are a different residual. (2) gated DeltaProduct: gdp_update (anchor and verify forms), gdp_chunk, gdp_gate_norm_had_quant_i8g, the fused gdp projection rows: 4 rows plus a prep kernel, L (our r4d_gdn_* rows are one Householder step and cannot be reused as is). (3) clamped relu2: relu2_clamped_had_quant_i8g, relu2_clamped_quant_fp8, gemm_nt_q_relu2_had_i8g: 3 rows, S to M (libr3d-bc has gemm_i8_kpar_relu2_had_i8g without the tanh clamp 16: start from it). Already present for gfx1100, so not part of this item except to check shapes: moe_gemm_mxfp4a8 (libr3d: m16, mrow, tiled kernels, K % 128, equal classes; NOT in libr3d-bc, whose not-built list drops the r4d mxfp4 units: check #1426's a_group 32 and E8M0 code 0 against it), ple_conv, hc_enter, logits_gemm, rmsnorm_had_quant_i8g, ar_rmsnorm_had_quant_i8g, router sigmoid top-k, IQ8R GEMMs, all-reduce rows. The MTP couple ops (mtp_couple_*, eh_proj) were not found by name in any gfx1100 library.

2026-12-21 under the gpu lease. See docs/evidence/2026-12-21-nck02-tp1-control. Opt-in nck03-mxfp4 reduced M=1 group-32 XTX projection relative L2 vs libref from 0.419/0.216 to 0.000103/0.00000990. Strict BF16 parity remains open. The separate packed E2M1 signed DOT4 decode probe passed on both gfx1100, gfx1201 and gfx1030 cards. Keep packed expert storage and prototype direct group-32 INT8 activations on XTX at small M. Implement real sorted routing, measure packing, compare an equally specialized E4M3 control and qualify model logits before promotion. Retain the R9700 FP8 baseline. No serving dispatch or 6900 helper activation yet.

Matched wave-per-output screening across 160 rotating experts, ten per launch, now includes packed E4M3 through FP16 dot pairs. The gap to DOT4 is within run variation on XTX. Keep both packed paths for routed tests. Pre-expanding full weights to INT8 costs 33 vs 17 bytes per group and lost on all four cards with rotating weights. See rotating.txt in the NCK02 evidence.

Linked eleven opt-in gfx1100 rows in an isolated component check with cached objects. Device coverage, selection and parity remain pending the shared GPU lease.

Leased rad-kbench on XTX0, full Nano IQ8R-head shapes, scratch grouped expert port, 4096 MiB maximum per case, one case per geometry. Selected --max-tok 16 and 128 passes checked 75/75 and 119/119 cases against libref, worst relative L2 1.261e-4 and 1.920e-4. Local nck-profile/bench/check{16,128}.md. Rank-local testing remains separate.

Added opt-in gfx1100 dot2 for the two small Nano expert projections. A first scratch variant missed the negative clamp and produced repetition despite selected libref passes. Discard its timings. Use the signed product and projection oracle and require normal arithmetic completion before timing the revised path.

Normalizing E4M3 subnormals in the FP16 conversion eliminated 688 scalar product mismatches. Both signed projection tests and 112 selected local libref comparisons per layout passed. Diagnostic 164/164/184 A 127.74/350.45, B 129.04/354.52 single/four tok/s. Correct short answer in both. Awaiting matched build checks.

Use the 17 additional gfx1100 registrations together with the existing grouped MXFP4 and spechub libraries. The 2.12 graph selected 55 plugin bands. All 221 built-plugin tests passed. The proposal to duplicate upstream rows is displaced by the tested combination. Reopen on a missing selection or numerical regression. See docs/evidence/2026-12-22-nemochonk/README.md.

Limits of coverage. We did not benchmark every rotation group, chain mode, shape and provider independently. The effective 2.12 library combination was checked. The 16-to-32 row performance transition remains for NCK21. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-20T09:24:41.041722+00:00 (created-by): Created by claude
- 2026-12-20T09:24:53.057366+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-20T22:08:58.326586+00:00 (updated-by): Updated: section:notes
- 2026-12-21T11:49:54.131907+00:00 (updated-by): Updated: section:steps
- 2026-12-21T12:15:09.010530+00:00 (state-transition): State: pending → in_progress

## Reviews

- RV9846
- 2026-12-21T12:30:07.716488+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-21T12:51:50.022736+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:07:04.483460+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:57:43.042644+00:00 (updated-by): Updated: section:notes
- 2026-12-21T16:45:20.772387+00:00 (updated-by): Updated: section:notes
- 2026-12-21T17:51:06.655091+00:00 (updated-by): Updated: section:notes
- 2026-12-21T18:47:36.075888+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:25:44.407651+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:25:53.517316+00:00 (state-transition): State: in_progress → superseded
- 2026-12-22T08:28:12.896743+00:00 (updated-by): Updated: section:notes
