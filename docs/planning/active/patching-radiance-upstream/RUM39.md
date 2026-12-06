---
id: RUM39
order: 0
plan: patching-radiance-upstream
state: pending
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
- [x] 2. (row `hc_read_e4m3_bc` built, 0 spills; see Measured below) Write the row in libr3d-bc (listed ahead of libr3; upstream source included by reference, never copied, no patching of native libraries), keeping the stored forms and numerics the upstream row defines.
- [ ] 3. Unit harness: bit-identical output to libr3's `hc_read_e4m3` on the kbench cases (or a stated tolerance where the order of a reduction changes).
- [ ] 4. kbench on the XTX and R9700: per-call time at M=1..64 against the table in the evidence note; target at or below 1.4 times the gfx1201 time at 1 to 4 rows, then the engine arm.
- [ ] 5. Engine window: Qwen4 IQ4R on the single XTX and tp2 XTX pair, decode and per-op profile; `hc_read` per call and ms/step; text hash and KLD against the stock reference; the served arm checked by the engine's kernel-selection line.

## Detailed Solution & Technical Design

Evidence: the kbench table (gfx1100 libr3 against gfx1201 libr4d, same container) and the engine per-op profiles of a single XTX, the tp2 XTX pair and the single R9700 (2026-12-07). Expected engine gain if the row reaches the R9700's 39 us: about 1.2 ms a decode step on one XTX (83 calls x 30 us = 2.5 ms of a 16.2 ms step at depth 3) and the same on tp2, which on its own does not close the tp2 deficit (13.2 ms against 11.0 ms); the other gfx1100 ops (`moe_gemm_q`, 98 us a call on one XTX against 67 us on the R9700) need their own measurement, because kbench cannot lay out the IQR expert table with the bump-2.5.0 build (see the evidence note).

### Root cause (step 1, from the shipped code objects, card-free)

`hc_read_fused_kernel` (the decode form at hc 4, n 2048 or 2560, 1 to 8 rows) carries `__attribute__((amdgpu_waves_per_eu(9, 9)))`, which caps it at 168 VGPRs for nine waves a SIMD. On gfx1201 (libr4d) the kernel needs 127 to 137 VGPRs and spills nothing. In libr3's gfx1100 build, the fp8 and WMMA compat paths need more than 168: every `hc_read_fused_kernel` instance reports vgpr 168, 119 to 137 spilled dwords and 384 to 404 bytes of scratch per lane; `hc_read_a_kernel` (F8) spills 119 to 132 and `hc_up_w_kernel` (256 VGPR) 61 to 66. Scratch traffic in a latency-bound kernel explains the cost at 1 to 4 rows (one block's critical path) and why 8 rows, which takes other forms (G/S, tiled) at gfx1100's selection, is cheaper. Measured by reading `.vgpr_spill_count` of the libr3.so and libr4d.so gfx code objects (scratch `qwen4-iq4r/isa`).

Target (owner direction 2026-12-07): the row lives in libr3d-bc (libr3 is being retired for the -bc libraries, RUM32/RUM21), listed ahead of libr3 in the kernel order. `hc_read.hip` there includes `r3_compat.h` (read from the libr3 component, not copied; it moves with the compat layer when libr3 retires), sets the cap through a preprocessor wrapper (`#define amdgpu_waves_per_eu(lo, hi) amdgpu_waves_per_eu(1, hi)`) and includes upstream's `r4d_hc_bf16.hip` unchanged; the registry adds `hc_read_e4m3_bc` (hc_write_read, which Qwen4 does not select, stays on libr3) with upstream's launcher, scratch, layout and shape hooks and Qwen4's geometry (hc 4, n 2048..2560). Card-free measured: fused and A kernels 0 spills at 243-245 VGPRs (6 waves a SIMD) against 119-137 spilled dwords under the upstream cap.

Rejected: two textual rules in libr3's `rewrites.txt` (the RAD47 mechanism). It works and anchors on the current pin and v2.6.0, but it adds coupling to a component that is being retired. Recorded here so it is not re-proposed.

### Measured (kbench, one 7900 XTX, Qwen4 IQ4R container, device us per call, cold weights, 2026-12-07)

| rows | libr3 inject=1 | -bc row inject=1 | libr3 inject=0 | -bc row inject=0 | gfx1201 libr4d inject=1 |
|---|---|---|---|---|---|
| 1 | 48.1 | 40.1 | 45.0 | 38.1 | 18.0 |
| 2 | 52.6 | 41.2 | 49.2 | 39.0 | 18.7 |
| 4 | 60.7 | 57.8 | 56.6 | 54.8 | 19.7 |
| 8 | 43.2 | 44.5 | 38.6 | 38.7 | 31.3 |
| 16 | 47.1 | 46.0 | 40.4 | 39.4 | 32.8 |
| 32 | 53.6 | 53.4 | 45.0 | 45.3 | 37.3 |

30 of 30 correctness cases pass (worst rel_l2 1.28e-2, as libr3). The spill removal is worth 17 to 22% at 1 to 2 rows and nothing from 4 rows up, so the cap was a real cost but not the main one: the row is still 2.2 to 2.9 times gfx1201 at 1 to 4 rows, and 4 rows (58 us) is slower than 8 (44 us). Next: the launch grid and ticket wait of the fused kernel at 4 against 8 rows. `hc_up_w` (66 spilled dwords at the 256-VGPR limit) is a code change, not a cap; queue it only if its share of the engine profile justifies it.

## Code Samples & Guidance

None yet. Keep every knob a manifest field if one is needed; no model-specific constants in the row.

## Files

- the upstream unit libr3 builds for `hc_read` (read only)
- a new `-bc` library for gfx1100 (name to be decided with the libr3d-bc and libr4d-bc layout)

## Validation

Steps 3 to 5 above.

## Effort & Risk

Medium. Risk: the engine's numerics for the hyper-connection read are pinned by the stored form; a different reduction order changes the last bits, so the validation is KLD plus a text hash, not byte equality, unless the row keeps the order.
