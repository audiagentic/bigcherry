---
id: RUM38
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-06T21:56:07.332353+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P2
---

# The R3 MoE helper refuses IQR-V4 expert weights on gfx1201

## Description

Qwen4 IQ4R-V4 (the community build, trellis-coded expert planes) cannot use the R9700 as the remote-MoE helper. With the two 7900 XTX as tp2 ranks and the R9700 as the head helper, the measuring run stops in the helper: `r3_moe_worker: expert (0,0): incompatible or unsupported pair/format unrecognised on gfx1201`, then the session refuses with "helper 0 (gfx1201): owned-expert selection refused". The engine itself serves the same weights on the R9700 and on the XTX through its own `moe_gemm_iqr` rows (libr4d, libr3), so the gap is in the helper worker's weight-format table, not in the stored form. Until then IQ4R models cannot use a helper, and the layout "tp2 on the XTX pair plus the R9700 holding the cold experts" is closed to them.

## Steps

- [ ] 1. Card-free: find the format table the helper worker checks (libr3moe `r3_moe_worker`, its expert pair/format switch) and list the stored forms it knows (W4, IQ8R, the others) against the IQR-V4 plane (`trellis:codes=u4[1x1],scale=f32[1x*],trellis=i8{65536x1},trellis.mad=u32...`); name the missing form and the kernel row that decodes it (`moe_gemm_iqr`).
- [ ] 2. Decide where the form lives: an extension row in our libr4d-bc/libr3moe overlay (include upstream source, never copy) or a managed patch only if upstream cannot be changed in time; no flag, no shim.
- [ ] 3. Unit harness: one expert through the helper path against the engine's own `moe_gemm_iqr` result (bit-identical, or KLD-bounded where the kernels differ).
- [ ] 4. Card window: Qwen4 IQ4R tp2 XTX pair + R9700 helper (budget floor and cold-first seed), decode 1-stream/4-stream, KLD against the IQ8R reference, text hash against the single-card run.

## Detailed Solution & Technical Design

Evidence: `<tmp>/qwen4-iq4r/out4/c/serve.log` (2026-12-07). Not urgent while a single R9700 serves IQ4R at 214 tok/s one stream; it matters if tp2 or a helper layout must serve the IQR file. Expected benefit is unknown: the first tp2 measurements without a helper (175 to 182 tok/s) are below the single card.

## Code Samples & Guidance

None yet.

## Files

- `libr3moe` helper worker (expert format switch)
- `engines/radiance/components/moe-remote`

## Validation

Step 4 above.

## Effort & Risk

Medium; the risk is a second decode path for the IQR plane that drifts from the engine's.
