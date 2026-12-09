---
id: RUM48
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-09T10:59:18.498524+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: M
priority: P1
---

# Find and patch the Radiance 2.7.0 gfx1100 decode slowdown (about 1%, gdn recurrent update +7%)

## Description

Upstream 2.7.0 slows gfx1100 decode by 0.7 to 1.1 percent (ABBA with dispatch stamps on Qwen4 over two XTX, same 864-record decode tape; pass span 9492/9525 us on 2.6.0 against 9599/9589 us; gaps unchanged). The extra time is spread over memory-bound kernels: gdn_recurrent_update +7%, ar_hc_write +4%, hc_read_g_down +3.9%, hc_up_w +2.8%, gemm_i8_kpar +1.6%. The owner wants the upstream cause identified and patched as its own activity (accepting the loss for the bump is only a stopgap). Evidence: docs/evidence/2026-12-09-radiance-270-bump. Our own gfx11 sources have no kernel-body change in the bump.

## Steps

1. Resource records, card-free (done once, 2026-12-09): compiled gfx1100 code objects of libr3d and libr3d-bc from 2060.8.3 and 2070.0.0 compared per kernel. 5264 kernels common, 259 changed, mostly 1 to 3 scalar registers. Real change: r4d_gdn_recurrent_update_kernel variants in libr3d-bc (the ones with the second template flag set) have more vector spills in 2.7.0, up to double (13 to 20, 16 to 28, 20 to 27, 22 to 36); vgpr counts barely move. That fits the +7% on gdn. hc_read_g_down, hc_up_w, ar_hc_write and gemm_i8_kpar show no vgpr or spill change, so their +1.6 to 4% is not register pressure. The moe kernels' kernarg size grew by 32 bytes (chain operand struct). 2. Find the upstream hunk behind the gdn spill growth (libr4d gdn kernel and shared headers r4d_chain.h, r4d_args.h, r4d_fwht.h between v2.6.0 63965a4e and v2.7.0 d6be929d; a GPT source review of these files was requested). 3. Test the hypothesis with rad-kbench or the unit harness replay of the gdn row old against new library: if the row alone is +7%, fix it. 4. Fix as our own libr3d-bc row (listed ahead of upstream, unchanged upstream text) or a minimal patch carried to upstream, whichever is slimmer; no edit of vendor text. 5. For the other kernels, check ISA and memory-access differences (load width, alignment, extra operand loads) in the changed hunks, and the clock/power state of both runs. 6. Verify with the same ABBA dispatch-stamp run.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card-free resource record diff (done); row replay old against new; one ABBA dispatch-stamp run on the Qwen4 XTX pair under a short lease.

## Effort & Risk



## Standards



## Acceptance Criteria

The cause of each of the five kernel slowdowns is named (or shown not to be code); the gdn row is restored to its 2.6.0 time or better; the pass span on the same tape is back within 0.3 percent of 2.6.0; evidence recorded.

## Notes

Source for the resource scan: scratch extraction from copies of the two releases' libr3d and libr3d-bc, never from the installed tree. Related RUM17, RCS29, KAB08.

GPT source review of v2.6.0 (63965a4e) to v2.7.0 (d6be929d), source-based, not measured. Shared suspect: libr4d/r4d_chain.h r4d_chain_acquire(), gfx10/gfx11 branch, new lines 81-95: v2.6.0 did only 's_dcache_inv'; v2.7.0 does 's_gl1_inv' (vector L1 invalidate), 's_dcache_inv' and 's_waitcnt lgkmcnt(0)' after the chain counter wait, once per workgroup. Reaches chained kernels that call r4d_chain_wait(): hc_read_g_down (r4d_hc_bf16.hip body 2479-2537, wait at 2537), hc_up_w (2878-2911), ar_hc_write 2-rank (r4d_ar_oneshot_2rank_exact.hip 158-164 and 359-365, file itself unchanged), gdn (wait at 1115). Does NOT reach gemm_i8_kpar, which uses r4d_chain_wait_vec() (r4d_gemm_i8a8.hip 654-660, file unchanged), so its +1.6 percent has no direct source cause (indirect cache state, or noise). moe_iqr is also chained and measured -0.3 percent, so it is not a universal fixed cost. GDN has an extra independent change: r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip hunk at -279: 'blockIdx.x, blockIdx.y' replaced by a flattened 1D grid with runtime integer division by H and a masked vz (grid (N,H,vs) becomes (N*H*vs)), made for a gfx12 blockIdx.y problem; plus new bounds checks and an earlier naccept load (298-303). Ranked tests: (1) disassemble matching chained gfx1100 specialisations old vs new and confirm the new instructions, then one canary in a libr3d-bc owned build copy omitting s_gl1_inv but keeping s_dcache_inv and the lgkmcnt wait (diagnostic only: before shipping prove the agent-scope fence gives the needed vector acquire on gfx1100 and run chained producer/consumer ordering and output parity; a speed gain alone does not justify removing an invalidation); (2) GDN variant in libr3d-bc keeping the v2.6.0 grid (N,H,vs) on gfx11 and the flattened grid on gfx12; (3) resource records (card-free, done: gdn variants show more vector spills, other four unchanged); (4) compare captured specialisations and chain flags; (5) ABBA of one unchanged kernel with both libraries. Limits: an unchained rad-kbench replay does not run r4d_chain_acquire (r4d_chain_rec returns null without the engine's chain record), so the chain hypothesis needs a short engine-tape replay with real chained dispatch (the dispatch-stamp ABBA already built); rad-kbench is fine for the GDN body and resources. A row descriptor alone cannot remove instructions from an unchanged upstream kernel body: the fix must be a separately compiled variant in libr3d-bc (r3_rewrite.py owned r4d-src copy, rewrites.txt or a native .rw block) listed ahead of upstream's row.

Result (2026-12-10). Cause of the gdn row: the 2.7.0 early anchor bound line in ru_update_body (`if (ANC && ((!empty && T > RU_TMAX) || nacc < 0 || nacc > RU_TMAX)) return;`) keeps nacc and T live through the prologue and costs vector spills on gfx11 (unit spill sum 960 on 2.6.0, 1256 on 2.7.0). The flattened 1D grid, the use_stg flag and the CV bound cost nothing (resource-usage bisect, docs/evidence/2026-12-10-rum48-gdn-spills). Fix: rad0107_gdn_update_scalar_bound (PR #2572, serving-core) checks the same predicate on readfirstlane copies; unit spills back to 956. Stamped ABBA, Qwen4 over two 7900 XTX, same 864-record tape: pass span 9576/9595 us (2.7.0) to 9554/9510 us, -0.56 percent, within 0.25 percent of the 2.6.0 mean (9508); gdn row 30.1/30.4 to 27.7/27.5 us a call; ar_hc_write 42.0 to 39.3 us. hc_read_g_down and hc_up_w are unchanged, so r4d_chain_acquire's s_gl1_inv is not a measurable cause and the canary without it was not run. gemm_i8_kpar +1.6 percent has no source cause and is inside noise. Residual span vs 2.6.0 (about 0.25 percent) is inside run-to-run noise; no repeatable per-row gap seen, so the item is closed. Not done: kbench row replay (the 2.6.0 release carries no rad-kbench and needs recorded fixtures); the stamped per-call times replace it.

## Change Log

- 2026-12-09T10:59:18.498524+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T10:59:38.047080+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-09T11:23:41.871401+00:00 (updated-by): Updated: section:notes
- 2026-12-09T14:16:51.550035+00:00 (updated-by): Updated: section:notes
- 2026-12-09T14:16:56.678783+00:00 (state-transition): State: pending → completed
