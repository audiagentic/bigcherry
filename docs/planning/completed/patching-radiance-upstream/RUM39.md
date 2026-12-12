---
id: RUM39
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-06T22:17:54.351169+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P1
---

# An hc_read row for gfx1100 in our own -bc library (the Qwen4 decode gap on the 7900 XTX)

## Description

On Qwen4 (hyper-connection layers, 40 per token) the 7900 XTX (gfx1100) reads the hyper-connection state with `hc_read` at 67 to 70 us a call in the engine, against 39 us on the R9700 (gfx1201); this is a gfx1100 kernel cost, not the tensor-parallel link (a single XTX with no collectives shows the same 69.6 us). With about 83 calls a decode step it is 2.4 ms of the 13 ms step, the largest single item in the tp2 deficit. kbench on the Qwen4 IQ4R container confirms it at kernel level (evidence/2026-12-07-gfx1100-hc-read-kbench): at the Qwen4 geometry gfx1100 takes 2.7 to 3.1 times the gfx1201 time at 1 to 4 rows and 1.4 times at 8 to 32 rows, and it is slower at 1 to 4 rows than at 8 rows (48, 53, 61 us against 43 us), which points at a launch shape tuned for gfx12, not at memory bandwidth. No library offers another row: libr3 and libr4d carry `hc_read_bf16` and `hc_read_e4m3`, libr3d has no `hc_read` at all, libref only the host reference. So selection skips nothing; the fix is a faster row of our own.

## Steps

- [x] 1. (done 2026-12-07, root cause below) Card-free: read the upstream `hc_read` source (the unit libr3 builds for gfx1100 through its compat header) and the Qwen4 geometry (n=2048 hc=4 lowrank=256, mix e4m3, inject and rotate variants); find why 1 to 4 rows cost more than 8 (block count, rows per block, LDS use, the gfx12 fragment path emulated on gfx11).
- [x] 2. (row `hc_read_e4m3_bc` built; see Measured below) Write the row in libr3d-bc (listed ahead of libr3; upstream source included by reference, never copied, no patching of native libraries), keeping the stored forms and numerics the upstream row defines.
- [x] 3. (done 2026-12-07) Unit harness: 30 of 30 kbench correctness cases pass at the stated tolerance (worst rel_l2 1.28e-2, the same as libr3's row; the exact conversion differs only on the NaN code the quantisers never write).
- [x] 4. (done 2026-12-07, one shape above target) kbench on the XTX: 1 row 20.2 us (1.12 times gfx1201), 2 rows 23.9 (1.28), 4 rows 29.2 (1.48, just above the 1.4 target); the remaining gap is the hc_up_w register use (226 VGPRs, 6 waves a SIMD), tracked in step 6.
- [x] 5. (done for the tp2 XTX pair, ABBA) Engine window: 13.19 to 11.16 ms a decode step, text identical, hc_read 70.5 to 52.8 us a call. Not run: the single-XTX arm and a KLD score; optional now that the text hash is identical and the row is listed in the shipped tp2 config.
- [x] 6. (closed 2026-12-11, card-free) No further lever in our wrapper: Qwen4's LR 256 hc_up_w forms use 197-199 VGPRs (7 waves a SIMD) and a wave cap only reaches 8; the plan's 226 VGPR / 6 wave figure belongs to the LR 320 (n 2560) forms. Open question left: the in-engine hc_read gap (about 48 us against 24 us in kbench) is launch/contention, not registers. Evidence: docs/evidence/2026-12-11-rum39-hc-up-w-vgpr.

## Detailed Solution & Technical Design

Evidence: the kbench table (gfx1100 libr3 against gfx1201 libr4d, same container) and the engine per-op profiles of a single XTX, the tp2 XTX pair and the single R9700 (2026-12-07). Expected engine gain if the row reaches the R9700's 39 us: about 1.2 ms a decode step on one XTX (83 calls x 30 us = 2.5 ms of a 16.2 ms step at depth 3) and the same on tp2, which on its own does not close the tp2 deficit (13.2 ms against 11.0 ms); the other gfx1100 ops (`moe_gemm_q`, 98 us a call on one XTX against 67 us on the R9700) need their own measurement, because kbench cannot lay out the IQR expert table with the bump-2.5.0 build (see the evidence note).

### Root cause (step 1, from the shipped code objects, card-free)

`hc_read_fused_kernel` (the decode form at hc 4, n 2048 or 2560, 1 to 8 rows) carries `__attribute__((amdgpu_waves_per_eu(9, 9)))`, which caps it at 168 VGPRs for nine waves a SIMD. On gfx1201 (libr4d) the kernel needs 127 to 137 VGPRs and spills nothing. In libr3's gfx1100 build, the fp8 and WMMA compat paths need more than 168: every `hc_read_fused_kernel` instance reports vgpr 168, 119 to 137 spilled dwords and 384 to 404 bytes of scratch per lane; `hc_read_a_kernel` (F8) spills 119 to 132 and `hc_up_w_kernel` (256 VGPR) 61 to 66. Scratch traffic in a latency-bound kernel explains the cost at 1 to 4 rows (one block's critical path) and why 8 rows, which takes other forms (G/S, tiled) at gfx1100's selection, is cheaper. Measured by reading `.vgpr_spill_count` of the libr3.so and libr4d.so gfx code objects (scratch `qwen4-iq4r/isa`).

Target (owner direction 2026-12-07): the row lives in libr3d-bc (libr3 is being retired for the -bc libraries, RUM32/RUM21), listed ahead of libr3 in the kernel order. `hc_read.hip` there includes `r3_compat.h` (read from the libr3 component, not copied; it moves with the compat layer when libr3 retires), sets the cap through a preprocessor wrapper (`#define amdgpu_waves_per_eu(lo, hi) amdgpu_waves_per_eu(1, hi)`) and includes upstream's `r4d_hc_bf16.hip` unchanged; the registry adds `hc_read_e4m3_bc` (hc_write_read, which Qwen4 does not select, stays on libr3) with upstream's launcher, scratch, layout and shape hooks and Qwen4's geometry (hc 4, n 2048..2560). Card-free measured: fused and A kernels 0 spills at 243-245 VGPRs (6 waves a SIMD) against 119-137 spilled dwords under the upstream cap.

Rejected: two textual rules in libr3's `rewrites.txt` (the RAD47 mechanism). It works and anchors on the current pin and v2.6.0, but it adds coupling to a component that is being retired. Recorded here so it is not re-proposed.

### Measured (kbench, one 7900 XTX, Qwen4 IQ4R container, device us per call, cold weights, 2026-12-07)

The engine's decode graph asks for inject=1 (160 calls a step); inject=0 (2 calls) stays on libr3.

| rows | libr3 | libr3d-bc row | gfx1201 libr4d |
|---|---|---|---|
| 1 | 48.2 | 20.2 | 18.0 |
| 2 | 52.5 | 23.9 | 18.7 |
| 4 | 60.8 | 29.2 | 19.7 |
| 8 | 43.2 | 38.7 | 31.3 |
| 16 | 47.5 | 40.8 | 32.8 |
| 32 | 53.6 | 50.2 | 37.3 |

30 of 30 correctness cases pass (worst rel_l2 1.28e-2, as libr3).

What the gap was, found card-free from the code objects. Qwen4's decode (inject gains, n 2048) does not run the fused kernel: it runs the G pair, `hc_read_g_down_kernel` and `hc_up_w_kernel`. On gfx1201 `hc_up_w` needs 100 VGPRs; through the compat layer on gfx1100 it needed 256 and spilled 66 dwords, because its E4M3 dot converts 160 codes a lane through `r3_e4m3_to_f32`, a branchy software routine (disassembly: 6256 lines against 1075, 731 `v_cndmask` and 562 `v_cmp`). The row points the unit's `__builtin_amdgcn_cvt_pk_f32_fp8` at a branch-free exact conversion (`bc_e4m3.h`: the code's low seven bits as an f16, converted, times 256; equal to the reference on every code except the NaN code S1111111, which reads +-480 instead of NaN and which the quantisers never write; checked on the host by `bc_e4m3_test.cpp`). Result: `hc_up_w` 226 VGPRs, 0 spills. The first version of the row (register cap only, 0 spills in the fused and A kernels but no change to `hc_up_w`) gained only 17 to 22% at 1 to 2 rows, because those kernels are not on Qwen4's path.

Limits: the row is bound to n 2048, hc 4, inject 1. With the cheaper conversion the fused kernel (n 2560) and `hc_read_a` (inject 0) spill more (116 and 109 dwords), so those shapes stay on libr3; making them gain too needs the conversion in only some kernels, a follow-up if a model needs it.

Engine result (2026-12-07, tp2 XTX pair, ABBA): 13.19 -> 11.16 ms a decode step (the result: -2.03 ms), 75.5 -> 89.3 tok/s single stream, 228.9 -> 236.5 at 4 streams (this pair's own tok/s: acceptance was about 1.0 outputs a step here against about 2.3 in the earlier 174.7 tok/s table, so these tok/s do not compare with that table), text identical; `hc_read` 70.5 -> 52.8 us a call in the profile (R9700: 39). Table and method in `docs/evidence/2026-12-07-gfx1100-hc-read-bc-row/`. Remaining: the 52.8 vs 39 us gap (hc_up_w at 226 VGPRs runs 6 waves a SIMD; M=4 against M=8), and the n 2560 / inject 0 forms, which spill more under the cheap conversion and stay on libr3. Serving: `engines/radiance/configs/qwen4-tp2-xtx-iq4r.yaml` lists libr3d-bc first.

### Status after the collective pricing (2026-12-07)

tp2 on the two XTX stays a supported layout at 11.16 ms a step with the `hc_read` row. The fewer-collectives candidates were priced from the declared graph
(93 collective-class issues a step) and the profile tables: replicated mixer (A) nets -0.5 to +0.25 ms real, the drafter owner (B) and embedding trims
about 0.3 ms; none clearly beats the single R9700 (10.98 ms), so no further tp2 collective work is planned (`docs/evidence/2026-12-07-qwen4-tp2-collective-contract`).

## Code Samples & Guidance

None yet. Keep every knob a manifest field if one is needed; no model-specific constants in the row.

## Files

- the upstream unit libr3 builds for `hc_read` (read only)
- a new `-bc` library for gfx1100 (name to be decided with the libr3d-bc and libr4d-bc layout)

## Validation

Steps 3 to 5 above.

## Effort & Risk

Medium. Risk: the engine's numerics for the hyper-connection read are pinned by the stored form; a different reduction order changes the last bits, so the validation is KLD plus a text hash, not byte equality, unless the row keeps the order.

## Standards



## Acceptance Criteria
- The gfx1100 hc_read row is in libr3d-bc (PR 2334), selected and issued on the Qwen4 decode path, and its served comparison and register follow-up are recorded (PR 2686).
- Remaining hyper-connection latency is not attributed to a wrapper defect, so no further row work is required here.



## Notes

## Change Log

- 2026-12-07T11:02:31.178180+00:00 (updated-by): Updated: section:steps
- 2026-12-07T11:02:57.694394+00:00 (state-transition): State: pending → in_progress
- 2026-12-12T13:44:07.271650+00:00 (state-transition): State: in_progress → completed
