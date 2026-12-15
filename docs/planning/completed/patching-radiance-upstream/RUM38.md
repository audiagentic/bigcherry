---
id: RUM38
order: 0
plan: patching-radiance-upstream
state: completed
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
  down (2048 x 512) 598,040, so 1.716 MB an expert and 16.37 GiB for the 10,240 routed experts. The 64 KiB table is 6% of an expert, so the byte size is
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
   `moe_backend_test` cases with the real sizes above (1,118,280 / 598,040 an expert; 16.37 GiB total). No GPU.
2. **Admission.** `serving/experts.cpp` and the footprint code accept the 5-plane entry; `bc-serve explain` of a R9700-engine + XTX-helper config passes offline with the
   derived per-card budgets (two XTX at 24 GiB each hold 16.37 GiB with room); `worker_footprint_test` numbers. No GPU.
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

Closed 2026-12-15 against main. Delivered: the helper gives IQR experts all of the engine's expert math (#2914); a card check of the helper's IQR output against a host decode (#2909); the first start and comparison of Qwen4 IQ4R-V4 with helpers on release 2090.21.4 (docs/evidence/2026-12-15-qwen4-helper-layouts): both helper layouts start and serve, and after the comparison script's text-keyed table bug was fixed (#2911) helper-against-control KL is at the no-helper floor (6.5e-3 and 1.0e-2 mean against 6.6e-3 between two no-helper engine cards, top-1 98.0 to 98.6 percent). Result recorded: the helper layout is slower than no helper on every measure (95 against 229 tok/s on the XTX pair, 96 against 154 on the R9700), so IQR on a helper is a capacity feature and the layout 'tp2 on the XTX pair plus the R9700 holding the cold experts' is open but not faster. Remaining engine-first and placement work is RUM36, helper unification is RUM26.

## Effort & Risk

Medium; the risk is a second decode path for the IQR plane that drifts from the engine's; the oracle being the engine's own row bounds it. Four slices of at most 40 minutes.

### 2026-12-14 card-free probe: the refusal is the container reader, not the card (applies to every helper card)

`describe_expert` (`serving/experts.cpp`) was run over every routed expert of `qwen4-35b-a3b-iq4r-v4-df2.rad` (40 layers x 256 experts) against the helper
backends of gfx1201 (`w4nl64,iq8r,iq2_xxs,iqr`), gfx1100 (`w4nl64,iq2_xxs,iqr`) and gfx1030 (`w4nl64,iq8r`): **0 of 10,240 experts accepted on all three**. The
`MOE_FMT_IQR` contract and the `archs.yaml` entries (slice 1) are in place; they are not reached.

Cause: `describe_expert` requires the gate+up and the down matrix to carry the same encoding (`rad_enc_equal`, a byte comparison of the whole record). In this
container they differ in one field: the `trellis` plane's `block` is `[128,1]` for gate+up and `[256,1]` for down (codes, scales, `trellis.mad`, `scale.col`, scheme
`trellis`, transform `fwht128` and the 65,536-row table extent are equal). With the encodings unequal the descriptor is never built and the format prints as
`unrecognised`, which is why the message looked like a missing format.

What this means for slice 2: the helper needs a rule for the two matrices of one expert (compare everything but the trellis `block`, or carry one descriptor per
matrix), and the worker must size and upload the table per matrix. Whether `block` changes how the decode row reads the table is not known card-free; the engine's
own `moe_gemm_iqr` row reads it per matrix. gfx1030 lists no `iqr`, so only gfx1100 and gfx1201 can be IQR helpers once the reader accepts the pair. Until then no
Qwen4 helper layout passes owned-expert selection, so the engine-first window (RUM36 slice 4) does not apply to Qwen4.

### 2026-12-14 direction and sizing: the device series stays, and gfx1030 gets IQR rows

Direction (RSC35, 2026-12-04, restated by the lead): throughput first, TP2 XTX core, the remaining experts to the R9700 first and optionally the 6900 XT. The
capacity table (Qwen4's experts all fit the XTX pair at 8.18 GB a rank) shows helpers are not needed for capacity; they are for using all four cards' VRAM for
context and throughput, so slice 3 (device series) continues and Qwen4 helper arms join the no-helper baseline window once slice 3 passes its device row check.

Host-registry harness result (card-free, real container, same loader as the worker): on gfx1100 (libr3d-bc) the unfiltered selection already picks
`moe_gemm_iqr_bc`; on gfx1201 (libr4d) it picks the IQ8R row `moe_gemm_i8a8`, whose layout hook refuses the IQR planes, so the IQR branch selects with the registry's
encoding filter (a row whose layout hook refuses the expert's encoding is skipped) and gets `moe_gemm_iqr`. Layout and relayout both succeed on both archs for gate+up
and down; the device bytes an expert are 1,049,088 + 4,352 and 524,800 + 8,448 (the 64 KiB trellis table is not uploaded).

#### Slice 5: IQR rows for gfx1030 (the 6900 XT, 16 GB)

What exists: libr2d-bc already builds libr4d's `r4d_moe.hip` for gfx1030 through the compatibility header with an owned int8 tile (`r2_i8_tile.h`, the gfx12 byte
fragments on wave32), and libr3d-bc builds `r4d_moe_iqr.hip` unchanged for gfx1100 (`moe_iqr_rows.cpp` lists the row: libr4d's constraints, launchers and layout hooks).
What gfx1030 needs: (1) the same row descriptor in libr2d-bc (`moe_gemm_iqr_bc`, libr4d's launch, scratch and layout hooks), built from the unchanged unit through the
compat header; (2) the unit's `__builtin_amdgcn_sudot4` (signed weight by unsigned-biased activation) has no gfx1030 instruction, so the compat layer supplies it from
the signed `v_dot4_i32_i8` plus the bias correction (to be proved bit-identical to the gfx11 result in a unit harness: the products are exact within i32); (3) the
WMMA steps go through `r2_mma_i8`; (4) the unit's LDS use (the per-wave trellis tile `s_tr`) against gfx1030's 64 KiB LDS and wave32; (5) `archs.yaml` gfx1030 formats
gain `iqr` (the worker admits experts only from a library that lists the row). 16 GB: the 6900 XT's helper budget holds about 9,500 experts of Qwen4 at 1.59 MB
(all 10,240 are 16.3 GB), so it is a partial helper, not a full one.
Proof, card-free first: the row's constraints and layout hooks through the host registry harness on the gfx1030 library list (selection, layout, relayout byte-for-byte
equal to the gfx1100 build's), a compile of the unit for gfx1030, and a host emulation of the sudot4 replacement against all int8 pairs. Device: one `gpu3` selftest
row against the gfx1100 result on the same planes. Effort: M (about one day card-free, plus a short `gpu3` window); risk: the unit assumes gfx11/12 instructions beyond
sudot4 that only the compile shows.

### 2026-12-15 slices 1 and 2 verified against the real container and the released `bc-serve`

Slice 1 is #2347 and slice 2's reader change is #2807 (see above). Card-free check on `bc-radiance-2090.19.3`: gfx1201 and gfx1100 accept 10,240 of 10,240
Qwen4 IQ4R-V4 experts (gfx1030 refuses at (0,0), no `iqr` row yet); 1,716,320 bytes an expert, 17,575,116,800 bytes (**16.37 GiB**, not the 16.76 GiB written earlier)
in all; `bc-serve explain` of the R9700-engine + two-XTX-helper layout and of the XTX-pair + R9700-helper layout passes the native preflight offline with
derived helper budgets of 23,235 MiB (x2) and 29,978 MiB. Evidence: `docs/evidence/2026-12-15-rum38-slices-1-2/README.md`. The footprint test needs no IQR
case (the footprint does not depend on the weight format). A shipped Qwen4 helper config needs a Qwen4 heat seed in the bundle, which does not exist yet (slice 4).

## Standards



## Acceptance Criteria

The remote-MoE helper accepts Qwen4 IQR-V4 expert weights on gfx1201 and gfx1100, runs the engine's own expert math, and a Qwen4 IQ4R helper layout starts, serves and matches its no-helper control within rounding (met: #2914, #2909, docs/evidence/2026-12-15-qwen4-helper-layouts). Speed was not an acceptance condition and the helper layout is slower than no helper.

## Notes

2026-12-15 closed by the patch-reduction review (docs/design/radiance-patch-reduction-review-20261215.md); steps 1 to 4 of the original text are done or overtaken by #2873, #2909, #2914 and the 2026-12-15 evidence.

## Change Log

- 2026-12-15T12:45:33.493163+00:00 (updated-by): Updated: section:validation, section:notes
- 2026-12-15T12:45:47.591308+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-15T12:45:55.449601+00:00 (state-transition): State: pending → completed
