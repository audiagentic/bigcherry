---
id: GLM09
order: 0
plan: run-glimmer-tp3
state: superseded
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

Unit harness per row against a double reference and native against shim; KLD against a bf16-KV run; prefill speed against int8 KV.

## Effort & Risk



## Standards



## Acceptance Criteria

TP2 and TP3 Glimmer configs serve 16/8 (bf16_i8) KV with fast rows, and the KLD against bf16 KV is recorded. TP2 is met.

## Notes

2026-12-21 (AEDT), folded in from a duplicate item: the owner chose 16/8 (bf16 keys, int8 values) and asked for it to be built; plain bf16 serves as the quality reference. Findings: r4d_attn_paged_gqa8.hip (the h128 gqa8/gqa16 body) already includes the h256 gqa6 prefill and decode templates that rad0051 extends with the packed forms, and its launchers carry the Layout parameter, so head 128 needs the HEAD_DIM asserts relaxed and launchers, not new kernels (a probe unit compiled). Branch agent/glm12-kv168 has the gqa16 prefill and decode rows (attn_*_h128_gqa16_b16i8_bc), a harness b16i8 mode and a build; not yet run on a card. museglimmer also names its groups kv_full / kv_sliding, so rad_builder never applies the deployment's packed layout to them, and bf16_i8 turns into dtype U8 with no layout; bc-serve explain passes such a config. The window unit has no packed support and is the largest piece.

2026-12-21 (AEDT) card harness V5, one 7900 XTX, head-128 gqa16 rows (6 sampled query rows per case against a double-precision reference computed from the same stored cache, so it measures kernel arithmetic and bf16 output rounding, not what quantising the cache loses): all cases launch. rel_l2 packed 16/8 prefill 1.4e-3 to 2.1e-3 and decode 1.8e-3 to 2.0e-3; int8 rows on the same plugin prefill 1.7e-3 to 2.0e-3 and decode 1.8e-3 to 2.3e-3. That is the level bf16 output rounding alone gives, so the packed rows are as accurate as the int8 ones; no bf16 (16/16) row was in this run. Speed: decode is equal to int8. Prefill takes about twice the int8 time (2048 queries: 20.3 vs 9.5 ms at 32768 context, 77.9 vs 36.4 ms at 131072). The packed prefill still uses the shim form (the native exact form is gated on int8 keys), which is the likely but unproven cause. Kernel output only: the store op, engine gate, Glimmer opt-in, output quality (KLD) and serving are not covered.

2026-12-21 (AEDT) window K, KV quality (two 7900 XTX, Glimmer TP2, long corpus, 146329 positions, reference = bf16 keys and values): int8 KV (8/8) KLD mean 0.002905, median 0.000336, p99 0.02574, p99.9 0.10595, top-1 agreement 98.35%, perplexity ratio 1.000174; a repeat of the bf16 run scores exactly 0 (no run-to-run noise). This is the gap 16/8 has to close; 16/8 itself has not been measured.

2026-12-22 (AEDT) scoping of the window unit (libr4d r4d_attn_paged_window.hip, the last kernel without 16/8; 39 of 52 layers). It selects the cache form with KV8 (0 bf16, 1 e4m3, 2 int8) and assumes keys and values have one element width (ESZ). The packed row (bf16 K 256 bytes, int8 V 128, four f16 V scales 8; 392 bytes a slot at head 128) needs a new form at every place that depends on it: slot and tile sizes (KEY_BYTES / SLOT), the LDS tile loads of the decode body (lds2 / lds4, K and V scales), the WMMA prefill body (attn_wmma_kernel: key and value loads, per-key scales, one V scale per 32 values), and launch_attn's checks (dtype RAD_U8, slot width 392, strides in bytes), then catalogue rows and the exact native form for the new instantiation. Gate: unit harness against a double-precision reference, then KLD and serving. Not started.

2026-12-22 (AEDT) card window V6 (one 7900 XTX, unit harness): the packed 16/8 prefill in the exact native form is byte-identical to the shim-form build (V5) in all eight cases, and the decode and int8 prefill controls are identical too. Time, V5 then V6: q2048 at ctx 32768 20.3 to 9.8 ms, at ctx 131072 77.9 to 37.8 ms (int8 row in the same run: 9.8 and 36.8). The earlier 2x gap of the packed prefill was the shim form.

2026-12-22 (AEDT) window row: the packed 16/8 form is written (KV8 3 in native/r4d_attn_paged_window.hip.rw, row attn_window_h128_gqa16_b16i8kv_bc), built, not yet run on a card (window V7 queued: accuracy, native against shim, and the store row read back). Packed h128 attention rows exist for gqa 16 only; the cache gate keys on kind and head_dim, so a rank layout with another local gqa passes it and then finds no attention row. 16/8 KLD is unmeasured and needs a serving run.

2026-12-22 (AEDT) card window V7 (one 7900 XTX, unit harness): PASS. Packed window row rel_l2 1.39e-3 to 2.03e-3 (int8 row 1.62e-3 to 1.85e-3), native bytes identical to the shim form for both rows, packed window time equal to int8 (q2048 at ctx 131072: 1.618 vs 1.622 ms), store row read back PASS (160 rows, K exact, worst V error 0.500 codes). Open before merge: the int8 window row's hashes differ from the GLM11 S-run in the three short-query cases; window V9 (old plugin against new, same harness) is queued to settle it.

2026-12-22 (AEDT) card window V9: PASS. The int8 window row from the old plugin (so-168d) and the new one, same harness: 16 cases each, byte-identical, so the hash difference against the GLM11 S-run came from the harness (it now gives the row scratch memory). Merged main (with rad0127) builds and the release and patch tests pass (2448). PR #3327.

2026-12-22 (AEDT) after the model reviews: the museglimmer plugin refuses the packed cache unless the local gqa is 16 (only gqa-16 attention rows exist; a TP3 layout with gqa 8 needs its rows before this opens), and museglimmer_test covers that refusal and that a DFlash2 drafter's cache stays int8. Not covered by the harness: non-causal window, several sequences or KV heads, ragged batches; the serving run has to cover them.

2026-12-22 (AEDT) 16/8 KLD measured (lead): release 2110.12.0, two 7900 XTX, IQ8R, long corpus, 146,329 positions against bf16 keys and values. bf16_i8: mean 0.002629, p99 0.02034, p99.9 0.08804, top-1 98.558%, perplexity ratio 1.000033. int8: mean 0.002905, p99 0.02574, p99.9 0.10595, top-1 98.350%, ratio 1.000174. A bf16 repeat is at the 1e-7 level with top-1 1.0. Evidence: docs/evidence/2026-12-22-glimmer-kv-kld/. The shipped TP2 config moves to bf16_i8; TP3 stays on i8 while its 16/8 prefill uses the slow kernel. The lead reports equal TP2 prefill speed with the pipeline on (2,490 tok/s at 32K for both forms); that run is not part of this evidence.

2026-12-22 (AEDT) one thing left: h128 gqa 8 rows for bf16_i8 (prefill, decode, window) so the three-card config can use 16/8. Main has packed rows for gqa 16 only, and the plugin refuses the packed cache at other local gqa.

2026-12-23 (AEDT) correction to "one thing left": the three-card layout needs packed rows on both card families. The XTX ranks need gqa 8 (prefill, decode, window). The R9700 rank holds gqa 16, and it has no packed row either: ours are in libr3d-bc, which is built for the XTX only, and libr4d has none at head size 128. It needs prefill, decode, window and store in libr4d-bc. Then the model's gqa 16 check must allow gqa 8. RSC46 tracks 16/8 across all models.

Superseded by GLM15 step 8 for the outstanding TP3 work. The TP2 evidence and detailed packed row design remain here. bigcherry-4 owns the XTX window and R9700 chaining measurements, then bigcherry-2 owns the experimental rows. Keep the quality and timing checks in this design for GLM15. No three-card pass is claimed.

## Change Log

- 2026-12-21T02:26:07.765873+00:00 (created-by): Created by claude
- 2026-12-21T02:26:23.457920+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-21T11:02:33.180577+00:00 (updated-by): Updated: section:notes
- 2026-12-21T12:50:10.441301+00:00 (updated-by): Updated: section:notes
- 2026-12-21T12:50:24.508290+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:32:50.764277+00:00 (updated-by): Updated: section:notes
- 2026-12-22T01:30:09.588412+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:23.778202+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria, section:notes
- 2026-12-23T03:22:46.108985+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:28:14.638307+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:28:17.511970+00:00 (state-transition): State: pending → superseded
