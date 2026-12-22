---
id: NCK02
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-20T09:24:18.636305+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: L
---

# TP1 R9700 reference, BF16 versus INT8 output head and host-pool cost

## Description

After NCK01 establish a TP1 BF16-cache control on R9700. Verify the available IQ8R container hash and inspect output.weight, MTP and vision placement. Its manifest describes a BF16 head. Account for this separately from the proposed INT8 conversion. Record the head delta and quality before changing heads. Freeze one hash and head across each comparison and recapture references after any change.

## Steps

1. Add a conversion recipe under `engines/radiance/model-recipes/` for IQ8R trunk + int8 LM head + MXFP4 experts unchanged, from mistralai/NemoChonk-Nano-95B-A7B-Preview pinned by revision and file hashes.
2. Add a model entry (size, hash) and a TP1 config: `placement: expert_tiered`, explicit `host-pool-mib`, `vision-tower-placement: ram`, `kv-cache-dtype: bf16`, MTP auto.
3. `bc-serve explain`, then serve: greedy text, 4-stream correctness, a 13K needle.
4. Measure decode ms/step at 1 and 4 streams, TTFT at 8K, 32K, 128K and 262K, and sessions admitted at 262K.
5. Host-pool curve: step time and routes to non-resident experts per step at three KV reservations (resident share about 28%, 40%, 49%).
6. Record top-k logits on the 27B identity corpus as the TP1 reference for NCK04 and NCK07.

## Detailed Solution & Technical Design

TP1 on the R9700 needs no BigCherry kernel work: every mistrallarge5 row in #1394 is libr4d. It is the same-architecture exact reference that the mixed TP3 world is gated against.

**Conversion.** Upstream's "IQ8R + int8 head" recipe: int8 with a u8 scale per 256 of K and fwht128 on the trunk linears (`gdp_in`, `gdp_out`, `attn_qkv`, `attn_output`, `attn_idx_wq_b`, `ffn_up`, `ffn_down`, `ffn_latent_in`, `ffn_up_shexp`, MTP equivalents); `ffn_latent_out`, router, `attn_idx_wkw`, norms and `eh_proj` stay bf16; `output.weight` int8 with a bf16 scale per 128; experts copied as MXFP4. Modelled size about 55.3 GiB with the tower. Do not use the community "derisked" checkpoint.

**Host-pool curve.** Modelled resident share at 1, 4 and 8 sessions of 262K: 49%, 40%, 28%. Upstream's 2 x R9700 TP2 kept about 13 GiB in the host pool at 130 tok/s, so routing may be skewed enough that residency matters little; NemoChonk's load-balancing bias argues the other way. The curve decides how much of the TP3 case rests on residency.

## Code Samples & Guidance

Config outline (keys to confirm against the tag's config reference):

```yaml
models:
  nemochonk:
    model: nemochonk-nano/rad/nemochonk-nano-iq8r-i8head.rad
    tp: 1
    placement: expert_tiered
    host-pool-mib: 40960
    vision-tower-placement: ram
    kv-cache-dtype: bf16
    max-model-len: 262144
    num-speculative-tokens: auto
    long-prefill-token-threshold: 256
```

Measurement table:

```text
resident%  KV MiB  ms/step 1s  ms/step 4s  host routes/step  TTFT 8K/32K/128K/262K  sessions@262K
```

## Files

engines/radiance/model-recipes/nemochonk-nano-iq8r-i8head.recipe; config/models.toml; engines/radiance/configs/nemochonk-r9700.yaml; docs/evidence/<date>-nck02-tp1-control/.

## Validation

Greedy output correct with a 13K needle found; 4 streams correct; the measurement table filled from one build; the reference logits stored with their build id.

## Effort & Risk

Large. Use the 2.11.0 pin. Set the host pool explicitly and verify file limits.

## Standards

- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.
- The 2.11.0 bump is owned by patching-radiance-upstream (after RUM53); this item does not change the pin.
- Model recipes are pinned by revision and file hash; the container hash goes in config/models.toml.
- docs/reference/testing/STANDARDIZED_PATCH_VALIDATION_CRITERIA.md for the run record.
- Modelled figures in this item are replaced, not averaged, by measured ones; any figure not measured stays marked as modelled.

## Acceptance Criteria

TP1 serves correctly and the control table, the host-pool curve and the identity reference are recorded.

## Notes

2026-12-20 planned from analysis only.

2026-12-21 TP1 runs under the exclusive lease. Verified the older BF16-head conversion only serves with MTP disabled and measured through 131070 tokens. The cold 262142-token request exposed a sparse score width one page short of BatchBuilder::size_set (rad0124 experiment). The corrected IQ8R INT8-head conversion activates MTP depth 3. The two releases also differ in group width and quantized projections. Do not interpret a comparison as an isolated output-head change. The corrected BF16 KV reference covers 7104 positions. Host placement sweep remains open.

2026-12-21 isolated nck02-pitch plugin completed 262142 uncached input tokens plus one output in 495.662 s on the corrected INT8 head, BF16 KV, MTP 3. Four-slot limits 65536/131072/262144 gave 59.18/63.23/63.04 aggregate tok/s at four clients, with 24.89/27.61/33.04 GiB of host-routed weights. Single-slot 1048576 admitted 10.21 GiB KV and completed short requests only. See docs/evidence/2026-12-21-nck02-tp1-control. Per-step nonresident route counts, matched head quality and deep retrieval on the corrected model remain open.

Use the verified IQ8R INT8-head conversion as TP1. The three host reservations and cold 262142-token completion are in docs/evidence/2026-12-21-nck02-tp1-control. NCK07 repeated the TP1 control on 2.12 against the native trunk. Per-step miss attribution and an isolated head conversion were outside this control. Reopen for single-card deployment. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-20T09:24:18.636305+00:00 (created-by): Created by claude
- 2026-12-20T09:24:29.468639+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-21T11:49:46.733685+00:00 (updated-by): Updated: section:description, section:effort_risk
- 2026-12-21T11:51:37.011590+00:00 (updated-by): Updated: section:title, section:effort_risk
- 2026-12-21T12:15:01.112963+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T12:41:36.540711+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:22:37.159086+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:25:24.075634+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:25:35.951623+00:00 (state-transition): State: in_progress → completed
