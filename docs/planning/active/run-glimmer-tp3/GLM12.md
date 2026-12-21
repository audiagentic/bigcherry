---
id: GLM12
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-21T10:40:20.923411+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
work: L
priority: P1
---

# Muse Glimmer KV 16/8 (bf16_i8), or bf16 KV if that answers the need

## Description

Owner request (2026-12-21, via the lead): KV 16/8 (bf16 K, int8 V) on Muse Glimmer, building it if needed. 13 global layers plus 39 sliding layers (window 2048). Served today with int8 KV.

## Steps

1. Measure whether int8 KV costs accuracy on Glimmer: KLD of i8 against a bf16 KV reference (no build).
2. Confirm with the owner whether the format or the accuracy is wanted.
3. Option A (config only): kv-cache-dtype bf16, the architecture's default; libr3d-bc already has the h128 gqa16 bf16kv rows. Add the exact native form of the bf16 global prefill row (GLM11 covers int8 only).
4. Option B (build 16/8): architecture patch (groups kv_full / kv_sliding never receive the deployment's packed layout, and bf16_i8 becomes dtype U8); packed contract for head_dim 128 and window groups (rad0050); h128 store, prefill and decode kernels (rad0051 asserts head 256); unit harness and KLD against bf16.

## Detailed Solution & Technical Design

Row bytes per head: int8 260, bf16_i8 392, bf16 512. Estimated global KV per card at 1M tokens, scaled from the measured int8 pool (not measured): int8 about 3.4 GiB, bf16_i8 about 5.2, bf16 about 6.8. bc-serve explain passes both bf16 and bf16_i8 Glimmer configs, so preflight does not catch the missing packed support.

## Code Samples & Guidance



## Files



## Validation

KLD against bf16 KV on two XTX; unit harness bytes and error for every new row; serving check with needle and long session.

## Effort & Risk



## Standards



## Acceptance Criteria

The owner's choice of KV format serves Glimmer at the required context and session count with KLD no worse than the int8 cache, and any new kernel passes the unit harness.

## Notes

2026-12-21 (AEDT): the owner chose the format, bf16 keys with int8 values (16/8). Option B is taken; plain bf16 serves as the quality reference.

2026-12-21 (AEDT) scoping: r4d_attn_paged_gqa8.hip (the h128 gqa8/gqa16 body) already includes the h256 gqa6 prefill and decode templates that rad0051 extends with the packed B16 forms, and its launchers already carry the Layout parameter. To do for head 128: lift the HEAD_DIM == 256 asserts (bc_b16_prefill_impl.h, bc_b16_decode_impl.h) and check the KB paths for 256 assumptions; new b16i8 prefill/decode entries and rows; the page-16 store at head 128; rad0050/rad0051 gates (head 256, kv_layout_ok); museglimmer group naming. The window unit (r4d_attn_paged_window.hip) has no packed support and is the largest piece.

## Change Log

- 2026-12-21T10:40:20.923411+00:00 (created-by): Created by bigcherry-2
- 2026-12-21T10:40:26.282552+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-21T10:42:45.008109+00:00 (updated-by): Updated: section:notes
- 2026-12-21T10:44:17.771130+00:00 (updated-by): Updated: section:notes
