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

Evidence of the refusal: `<tmp>/qwen4-iq4r/out4/c/serve.log` (2026-12-07). Findings of the card-free reading (2026-12-07):

- **The kernels exist; the helper plumbing does not.** The engine serves `moe_gemm_iqr` on the XTX from libr3 (prio 50) and on the R9700 from libr4d;
  both are rows over the same stored planes, with the same `i8a8h` activation pair the IQ8R helper path already publishes. The refusal comes from the helper
  backend contract (`moe-remote/moe_backend.h`: `MoeWeightFormat` knows `w4nl64`, `iq8r`, `iq2_xxs`; `probe()` returns `MOE_UNSUPPORTED_FORMAT` for the rest;
  `archs.yaml` lists the formats per card; `serving/experts.cpp` prints the "incompatible or unsupported pair/format" line).
- **The stored form** of one routed expert (container `qwen4-35b-a3b-iq4r-v4-df2.rad`): 5 planes a matrix: u4 codes (rows x cols / 2), f32 scales per row,
  a 65,536-byte trellis table per matrix, 8 bytes of `trellis.mad`, a small row-group plane (16 to 64 bytes). Gate+up (1024 x 2048) is 1,118,280 bytes,
  down (2048 x 512) 598,040, so 1.716 MB an expert and 16.76 GiB for the 10,240 routed experts. The 64 KiB table is 6% of an expert, so the byte size is
  **read from the container's planes, not computed from rows and columns** (unlike `matrix_bytes()` for the closed forms).
- **IQ8R is the template**: the helper's IQ8R path (`moe_remote_gpu.h` branches at the weight upload, the activation pair, the op params `a_group`, the combine)
  already runs a `moe_gemm_q` row over int8-pair activations; IQR differs in its weight planes and the row it selects, not in the data flow.

### Capacity gain (R9700 as engine, experts moved to the XTX helpers)

R9700 budget today (`qwen4-r9700-iq4r`, host-tiered experts): 31.86 GiB card, 3.37 GiB static, experts 9.69 GiB resident, KV 16.57 GiB = 1,572,892 tokens at
10.70 KiB a token (i8 KV), configured 4 sessions of 393,216. With the experts on helpers the 9.69 GiB goes to KV: 26.3 GiB = about 2.5 M tokens (+0.93 M).
What that buys: one session at the model's 1,048,576 context (11.2 GiB) already fits **without** helpers; two such sessions (22.4 GiB) fit only with the
experts off the card. Nothing below 1.57 M tokens of live context needs the helper.

### Decode cost (bound from the Flash-Next profile, `docs/evidence/2026-12-07-qwen4-flashnext-profile`)

Single R9700 step 10.98 ms, of which routed expert GEMMs are about 3.0 ms real (5.54 ms profiled x 0.55). With the experts remote, the engine adds one
inject and one combine a layer: Flash-Next on four GPUs (single engine rank, helper wait only) measures 144 us a layer = 5.8 ms over 40 layers; the Qwen4 IQ8R
tp2 helper layout 515 us a layer (it carries the 2-rank reduction), so 250 us is a pessimistic single-rank figure. Bound: step 10.98 - 3.0 + 5.8..10.0 =
**13.8 to 18.0 ms**, i.e. 214 tok/s falls to about 165 .. 130 tok/s at one stream (-23% .. -39%). The helper layout is therefore a capacity feature (2 x 1 M-token
sessions on one R9700), not a speed one.

### Slices (each at most 40 minutes; 1 and 2 card-free, 3 card-free build plus unit harness)

1. **Contract.** `MOE_FMT_IQR` in `moe_backend.h` (format name `iqr`, `parse_formats`, plane-derived `expert_bytes`), `archs.yaml` formats for gfx1100 and gfx1201,
   `moe_backend_test` cases with the real sizes above (1,118,280 / 598,040 an expert; 16.76 GiB total). No GPU.
2. **Admission.** `serving/experts.cpp` and the footprint code accept the 5-plane entry; `bc-serve explain` of a R9700-engine + XTX-helper config passes offline with the
   derived per-card budgets (two XTX at 24 GiB each hold 16.76 GiB with room); `worker_footprint_test` numbers. No GPU.
3. **Helper compute path.** An IQR branch next to each IQ8R branch in `moe_remote_gpu.h` (upload of the 5 planes through the row's own layout hook, op params, pair
   activations); the oracle is the engine's `moe_gemm_iqr` on the same planes (same kernel: bit-identical), via the unit harness (`unit_harness.py plan/build` card-free; one
   10-minute `gpu0` window for the selftest). The host reference (`worker_hostref.h`, IQ8R only, `-ENOTSUP` otherwise) is not extended: the engine row is the oracle.
4. **Layout and window.** Config `qwen4-r9700-xtxhelpers-iq4r` (R9700 engine, XTX pair helpers, head placement); one 25-minute window: decode 1 and 4 streams,
   text hash against the single-card run, KLD against the IQ8R reference, helper wait a layer from the profile; ship only if the 13.8 to 18.0 ms bound is met and a
   2 x 1 M-token session is admitted.

Recommendation: build slices 1 and 2 (cheap, card-free, and they make the refusal a planning-time answer); hold 3 and 4 until a workload needs more than
1.57 M tokens of live context on the R9700.

## Code Samples & Guidance

None yet.

## Files

- `libr3moe` helper worker (expert format switch)
- `engines/radiance/components/moe-remote`

## Validation

Step 4 above.

## Effort & Risk

Medium; the risk is a second decode path for the IQR plane that drifts from the engine's; the oracle being the engine's own row bounds it. Four slices of at most 40 minutes.
