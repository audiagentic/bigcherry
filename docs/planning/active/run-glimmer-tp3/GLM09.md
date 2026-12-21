---
id: GLM09
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-21T02:26:07.765873+00:00'
breadth: ''
skill: advanced
created-by: claude
work: L
priority: P2
---

# bf16_i8 (16/8) KV for Glimmer: packed layout at head_dim 128 with windowed groups, museglimmer opt-in, h128 rows

## Description

The owner's default KV for long sessions is 16/8 (bf16 K, int8 V: --kv-cache-dtype bf16_i8); the shipped Glimmer config uses i8 (8/8). At 2.11.0 with BigCherry's patches Glimmer cannot serve bf16_i8. Source facts, 2026-12-21:

1. `Engine::declare` refuses a packed layout unless the arch plugin sets its bit in `kv_layout_ok`; only qwen35_fp8 and qwen4exp_fp8 do, museglimmer does not.
2. `packed_kv_group_supported` (core/mem/packed_kv.h) requires head_dim 256 and a full KV group. Glimmer has head_dim 128 and 39 of 52 layers on a 2048 sliding window.
3. Every b16i8 attention row found is h256. None exists at h128 for gqa8 or gqa16 (decode, prefill, window, qrow), and the decode body of bc_b16_decode_impl.h static-asserts head_dim 256 for the hybrid K path.

KV per token on each TP2 card (arithmetic from row sizes, ignoring the window layers' per-session blocks): i8 3.30 KiB (the engine reports the same), bf16_i8 4.98 KiB, bf16 6.50 KiB; in 6.87 GiB about 8.0, 5.3 and 4.1 sessions of 262,144.

## Steps

1. Measure bf16 (16/16) first (correctness, speed, sessions): it needs no new code if the existing h128 bf16kv rows cover the layout, and it bounds what 16/8 can gain in quality.
2. Core: packed layouts at head_dim 128 and for windowed groups.
3. museglimmer: set kv_layout_ok and write the packed K/V.
4. h128 gqa8/gqa16 b16i8 rows: decode, prefill, window, qrow.
5. Gate on output identity against bf16 K and i8 V references and on speed.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

2026-12-21 (AEDT), folded in from a duplicate item: the owner chose 16/8 (bf16 keys, int8 values) and asked for it to be built; plain bf16 serves as the quality reference. Findings: r4d_attn_paged_gqa8.hip (the h128 gqa8/gqa16 body) already includes the h256 gqa6 prefill and decode templates that rad0051 extends with the packed forms, and its launchers carry the Layout parameter, so head 128 needs the HEAD_DIM asserts relaxed and launchers, not new kernels (a probe unit compiled). Branch agent/glm12-kv168 has the gqa16 prefill and decode rows (attn_*_h128_gqa16_b16i8_bc), a harness b16i8 mode and a build; not yet run on a card. museglimmer also names its groups kv_full / kv_sliding, so rad_builder never applies the deployment's packed layout to them, and bf16_i8 turns into dtype U8 with no layout; bc-serve explain passes such a config. The window unit has no packed support and is the largest piece.

## Change Log

- 2026-12-21T02:26:07.765873+00:00 (created-by): Created by claude
- 2026-12-21T02:26:23.457920+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-21T11:02:33.180577+00:00 (updated-by): Updated: section:notes
