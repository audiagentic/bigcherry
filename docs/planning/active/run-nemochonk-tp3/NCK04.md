---
id: NCK04
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-20T09:25:04.004043+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# i8 K and V for sparse MQA on libr4d

## Description

Upstream serves sparse-MQA KV in bf16 only (`kv-cache-dtype` not wired for mistrallarge5). Add i8 K and V with a per-token scale to the KV store and `mqa_attn_sparse` in libr4d, keeping the FP8 indexer keys. Halves KV per token from about 10.16 to 5.73 KiB (modelled). Only the R9700 holds KV in the design. Design: [docs/design/nemochonk-nano-tp3-attention-rank.md](../../../design/nemochonk-nano-tp3-attention-rank.md) section 7.

## Steps

1. Wire `kv-cache-dtype` for mistrallarge5: bf16 (default) and i8; refuse fp8 with a reason until fp8_ds is chosen.
2. i8 store: per token and layer, 256 i8 K + 256 i8 V with one scale each, under the rad0048 KV contract.
3. `mqa_attn_sparse` i8 row for decode, verify (up to 4 rows a stream) and prefill at 16 local heads.
4. Pool sizing and admission from the i8 row bytes (rad0029, rad0074 paths).
5. Quality: KLD and top-1 against bf16 KV on NCK02's reference.

## Detailed Solution & Technical Design

KV rows today: bf16, 8 layers x (256 K + 256 V) x 2 B = 8 KiB, plus 8 x 132 B FP8 indexer keys and the MTP layer. With i8: 8 x 520 B (plus scales) = 4,160 B, total about 5.73 KiB a token. The indexer selects 2,048 tokens per query, so attention reads 2,048 i8 rows a layer and dequantises in registers.

BigCherry's i8 KV convention (rad0048 contract, rad0050-0052 kernels and geometries) gives the scale layout; reuse it rather than the 528-byte fp8_ds row. If upstream wires fp8_ds first, compare both on the same reference and keep the better at equal size.

## Code Samples & Guidance

Row layout (per token, per attention layer):

```text
offset  bytes  field
0       256    K codes i8
256     256    V codes i8
512     4      K scale f32 (or 2 B bf16 + 2 B pad)
516     4      V scale
```

Quality gate:

```text
arm          KLD mean   p99.9   top-1
bf16 KV      ref        ref     ref
i8 KV        <= 0.003   <= 0.08  >= 97%   (proposed, owner to confirm)
```

## Files

engines/radiance/patches/<next>_mistrallarge5_i8_kv/; engines/radiance/components/kv-cache; tools/tests/patch.

## Validation

Patch tests and patch-lint pass; the i8 row passes the unit harness against a libref dequantised reference; KLD measured on NCK02's reference.

## Effort & Risk

Medium. Risk: the sparse kernel's tiling assumes bf16 rows; an i8 row may need its own select-and-gather.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md: anchored `patch.py`, one anchor per hunk, explicit already-applied no-op, `SUMMARY.md` metadata matching `patch.toml`, new package `state = "untested"`.
- KV changes follow the rad0048 ABI contract; no silent fallback to bf16 when i8 is asked for.
- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.

## Acceptance Criteria

i8 KV serves on TP1 with the quality gate met and admission sized from the i8 row; bf16 stays the default.

## Notes

2026-12-20 planned from analysis only. The quality thresholds are a proposal.

## Change Log

- 2026-12-20T09:25:04.004043+00:00 (created-by): Created by claude
- 2026-12-20T09:25:15.487062+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
