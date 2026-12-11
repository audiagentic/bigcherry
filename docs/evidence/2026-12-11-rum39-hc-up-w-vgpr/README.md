# RUM39 step 6: hc_up_w register use on gfx1100

Result: no further lever in our wrapper. Card-free; no lease taken, nothing measured on a card.

## Method

1. Read per-kernel `.vgpr_count` and `.private_segment_fixed_size` from the gfx1100 code objects embedded in the
   shipped `libr3d-bc.so` (2070.6.0): 39 ELFs in the fat binary, `llvm-readobj --notes`.
2. Compile `libr3d-bc/hc_read.hip` for gfx1100 with `-Rpass-analysis=kernel-resource-usage`; the numbers equal the
   shipped ones.
3. In a scratch copy of the wrapper, redefine `__launch_bounds__` to add `amdgpu_waves_per_eu(N,N)` before including
   the unit (N = 8, 9, 10, 12), compile again and compare all 574 kernels. The unit text is untouched.

## `hc_up_w_kernel` (32 variants in each row; no scratch in any)

| LR | form | VGPR now | waves now | VGPR forced 8 | waves | VGPR forced 12 | waves |
|---|---|---|---|---|---|---|---|
| 256 | chained | 199 | 7 | 181 | 8 | 181 | 8 |
| 256 | plain | 197 | 7 | 180 | 8 | 180 | 8 |
| 320 | chained | 219 | 6 | 123 | 10 | 123 | 10 |
| 320 | plain | 226 | 6 | 121 | 10 | 121 | 10 |

Forcing N = 8, 9, 10 or 12 gives the same code (the compiler stops at 181 VGPRs for LR 256).

## Findings

- Correction: the plan's "226 VGPRs, 6 waves a SIMD" belongs to the LR = 320 forms (hc n 2560), not to Qwen4's
  LR = 256 forms (197-199 VGPRs, 7 waves). The LR = 320 forms are not served by Qwen4.
- The spilling forms are all n 2560 / LR = 320: `hc_up_w_kernel` LR 320 at 256 VGPRs with 248-268 B a lane of
  scratch (the 64 variants other than the clean ones), `hc_read_fused_kernel` at 256 VGPRs with 448-468 B a lane.
- For Qwen4 a wave cap buys at most 7 to 8 waves a SIMD (181 VGPRs). A deeper cut needs a restructure of upstream's
  `hc_up_w_body`, an unpatched libr4d unit we include by reference. Estimated at most 0.3 ms of an 11.16 ms step
  (not measured), so no kbench window is spent on it.
- Open question, not registers: the in-engine `hc_read` gap (about 48 us on the XTX against 24 us in kbench) points
  at launch and contention behaviour.

Scratch with the raw remarks: `<dev-root>/tmp/bigcherry/rum39`.
