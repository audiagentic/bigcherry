---
id: NCK03
order: 0
plan: run-nemochonk-tp3
state: pending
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

1. From NCK01's row list, write the gfx1100 table (op, local shape at TP3, existing row or new).
2. Carry #1426 as a managed patch: `moe_gemm_mxfp4a8` honours `a_group` 32 and decodes E8M0 code 0 as 2^-127; archive it when upstream merges.
3. Port `gdp_update` and `gdp_chunk` (with its prep kernel) at 10 local heads, K 128, V 64, 3 Householder steps.
4. MXFP4 latent-MoE decode (768 in, 4,096 hidden) and a prefill path; router top-10 normalized sigmoid with bias; latent RMS norm.
5. `relu2_clamped` (tanh clamp 16), `wres_read`/`wres_write`; IQ8R GEMMs at K 3,072 for the TP3 N shares; `logits_gemm_i8_bc` span.
6. Unit harness: each row against libref, resources and timing at M 1, 4 and 16.

## Detailed Solution & Technical Design

The design keeps attention on the R9700, so the XTX port leaves out the four hardest rows: `mqa_attn_sparse`, the lightning indexer score and select, `dsa_quant` and the FP8 KV store. gfx1100 has no FP8 WMMA, so those would need an emulated path.

**Shapes at the design point** (rank shares 0.4/0.4/0.2):

| op | XTX local shape |
|---|---|
| GDP | 10 QK heads x 128, 10 V heads x 64 |
| `gdp_in` GEMM | K 3,072, N about 3,880 (10/24 of q, k, v, gate, beta, decay rows) |
| `gdp_out` | K 640, N 3,072 |
| dense FFN up/down | N 4,864 / K 4,864 |
| shared expert | 40% of its rows (width from NCK01) |
| routed experts | 215 whole experts a layer, latent 768, hidden 4,096 |
| LM head | 40% of 262,144 rows |

A community gfx1100 port (11 ops, around #1426) exists outside upstream. If it lands in the bump candidate, adopt its rows and keep only the shape checks and #1426 here.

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

## Change Log

- 2026-12-20T09:24:41.041722+00:00 (created-by): Created by claude
- 2026-12-20T09:24:53.057366+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-20T22:08:58.326586+00:00 (updated-by): Updated: section:notes
