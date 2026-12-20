---
id: GLM02
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-20T05:39:20.031609+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: L
---

# Glimmer 1.5 IQ8R TP2 control on the two RX 7900 XTX

## Description

Glimmer 1.5 IQ8R with i8 KV and DFlash2 on TP2 over the two XTX, modelled on `qwen27b-2xtx`. It is the control for GLM07 and the first BigCherry Glimmer layout. Upstream issue #1482 says the maintainers are taking IQ8R TP2 on two XTX themselves; if their change lands first, adopt it and drop the overlapping steps. Modelled (not measured): 15,853 MiB weights and 7,175 MiB KV pool per card with the tower in host RAM, about 27.4 ms a step, 8.1 sessions at 262K.

## Steps

1. Wait for RUM53 (2.9.0 to v2.10.1, plugin ABI 51) to release; do not bump separately. A later upstream tag with #1433 merged is raised under RUM53's process, not here.
2. Carry upstream PR #1433 (1.5 template and parser, video pooling, h128 GQA16 prefill KV split) as a managed patch in the `radiance` recipe, origin upstream; archive it whole when upstream merges it.
3. Restore the gfx1100 h128 GQA16 i8 rows dropped by RCS29 from tag `rcs29-libr3-restore` (decode, prefill, qrow, window: `attn_decode_h128_gqa16_i8`, `attn_prefill_h128_gqa16_i8`, `attn_qrow_h128_gqa16_i8kv`, `attn_window_h128_gqa16_i8kv`), class A into libr3d-bc, each in `EXPECTED_ROWS`. Port #1433's prefill KV split to gfx1100 only if GLM07 shows prefill on the critical path.
4. Check the gfx1100 GEMM rows select at hidden 6,656 and FFN 9,984 a rank (#1482: #1439 does not cover 6,656); restore or add the missing row through the unit harness.
5. Add `engines/radiance/configs/glimmer15-tp2-xtx-iq8r.yaml` from `qwen27b-2xtx`: IQ8R container, i8 KV, DFlash2, `vision.vision_tower_placement=ram`, context 262,144.
6. On cards: start, greedy text on the fixed prompts, 4 concurrent streams correct, one 262K session, image and video prompts.

## Detailed Solution & Technical Design

TP2 on the two XTX is both a layout BigCherry can ship and the exact reference GLM06 and GLM07 measure TP3 against, so it comes first even though TP3 is the expected winner.

**Release.** It rides on RUM53 (2.9.0 to v2.10.1, plugin ABI 51): Glimmer 1.5 needs v2.10's `museglimmer` plugin. No separate bump. #1433 (1.5 chat template and parser, video pooling, h128 GQA16 prefill KV split) is open upstream, so it is carried as a managed patch with `origin = "upstream"` and archived whole when merged.

**Layout.** Even TP2: each XTX holds one KV head and its 16 query heads (local GQA 16), 9,984 FFN rows (39 blocks), half the vocabulary. With the tower in host RAM that models at 15,853 MiB weights and 7,175 MiB KV pool a card. No ownership key is needed.

**Kernels.** At local GQA 16 the XTX need the h128 GQA16 i8 rows RCS29 dropped (decode, prefill, qrow, window); restore them class A into libr3d-bc from `rcs29-libr3-restore`, each listed in `EXPECTED_ROWS`. The dense i8 GEMMs were built for the 27B's hidden 5,120; #1482 notes #1439 does not cover 6,656, so check selection at K = 6,656 and N = 9,984 (FFN), 2,048 each for Q and gate (16 heads x 128), 128 for K and V, and restore or add a row through the unit harness where one falls back to libref.

**Config.** Start from `qwen27b-2xtx.yaml`: same cards and kernels list, `tp: 2`, `tp-wire: exact`, `p2p: "off"`, i8 KV, the IQ8R container with its DFlash2 drafter, context 262,144, tower in host RAM. Keep the all-reduce pin from the 27B two-card config until a sweep says otherwise.

**Upstream overlap.** If upstream's own IQ8R TP2-on-two-XTX change (#1482) lands before this item starts, take it under RUM53 and drop steps 3 and 4.

## Code Samples & Guidance

Config skeleton (values marked `?` are confirmed in GLM01 or by the container):

```yaml
cards: [0, 1]
models:
  glimmer15:
    model: radiance/<uploader>/muse-glimmer-1.5-30b-iq8r/<file>.rad
    tp: 2
    tp-wire: exact
    p2p: "off"
    max-model-len: 262144
    kv-cache-dtype: i8            # ? key name as in qwen27b-2xtx
    vision-tower-placement: ram   # ? key name from GLM01
x-bigcherry:
  schema: 1
  description: "Muse Glimmer 1.5 30B IQ8R over XTX, XTX (even TP2)"
  ranks:
    - {arch: "gfx1100", count: 2}
```

Restored rows follow the RCS29 restore path: copy from the tag, register in `attn_decode_rows.cpp` / `attn_prefill_rows.cpp`, add the name to `EXPECTED_ROWS`, add a unit-harness case. No new kernel source in this item.

## Files

`engines/radiance/recipes.toml`; a new patch package for #1433; `engines/radiance/components/libr3d-bc/attn_decode_rows.cpp`, `attn_prefill_rows.cpp` and `EXPECTED_ROWS`; the new config.

## Validation

patch-compose-check `--compile syntax --arch gfx1100,gfx1201`; unit harness for each restored row (resources, replay against libref); CPU smoke; on cards, the startup ledger's per-rank weights and KV pool against the modelled values.

## Effort & Risk

Large: waits on RUM53 and needs card windows under the exclusive lease. Risk: missing gfx1100 GEMM rows at 6,656.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md: the #1433 package starts `state = "untested"`, anchored `patch.py`, explicit already-applied no-op, `SUMMARY.md` metadata matching `patch.toml`.
- docs/reference/testing/STANDARDIZED_PATCH_VALIDATION_CRITERIA.md: build once (fat gfx1100,gfx1201), run per device.
- libr3d-bc README: restored rows are class A and are not reported as engine-qualified until the gfx1100 harness passes.
- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.
- RUM53 owns the version bump; this item does not change the pin.

## Acceptance Criteria

TP2 serves with correct greedy output and 4-stream correctness. Single-stream tok/s and ms a step, 4-stream tok/s, TTFT at 8K and 128K, and sessions at 32K and 262K are recorded as the control. Quality: no exact larger reference fits one card here, so a KLD on a short corpus against a CPU libref run, or against upstream's published 2xR9700 outputs (owner to choose).

## Notes

2026-12-20 planned from analysis only; nothing measured.

## Change Log

- 2026-12-20T05:39:20.031609+00:00 (created-by): Created by claude
- 2026-12-20T05:50:55.548143+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards
