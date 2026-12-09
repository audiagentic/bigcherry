# gfx1100 1-stream decode, 2.7.0 against 2.6.8.3: where the -1% is (2026-12-09)

Method: the engine's dispatch timestamps (`RADIANCE_AQL_STAMP=4`, card 0, every fourth pass) on the Qwen4 two-7900-XTX layout, one 192-token greedy request per launch, ABBA (old, new, new, old), each launch under a `gpu` lease. The old build is the 2.6.8.3 release, the new one the 2.7.0 build; the engine binary was wrapped only to set the variable (the manifest, kernels and data files are the builds' own). Passes of the 864-record decode tape, the first two dropped.

## Result

- Pass span (first start to last end on card 0): old 9492 and 9525 us, new 9599 and 9589 us: **+0.7 to +1.1%**, which is the -1% decode seen in the 2.7.0 measurement.
- Gaps between dispatches: median 3.24-3.36 us old, 3.32 new; no change in the chain itself.
- Kernel time per pass moves by the same fraction on kernels whose code did not change: hc_read_g_down +3.9% (+146 us), hc_up_w +2.8%, gemm_i8_kpar +1.6%, ar_hc_write +4.2%, gdn_recurrent_update +7%; moe_iqr -0.3%. Dispatch counts of the sampled passes differ by a few (DFlash accepts differ between passes), so per-call figures are rough: hc_read_g_down 46.8 -> 49.9 us a call.
- The 2.7.0 component diff for gfx11 is a zero-initialised operand struct and one `chain` operand read in bc_iqr_gemm.hip, plus a comment in hc_rows.cpp: no kernel body changed. The engine declares ten more ops and 78 more libref bands, and 2.7.0 chains hc_write_bf16, hc_read_bf16 and hc_write_read_e4m3 on gfx12 only.

## Reading

The slowdown is spread thinly over the memory-bound kernels, not in one kernel, one gap or one component. That points at the engine side of the rebase (compiler or code-object layout of the engine's own kernels, or launch-time operand handling), not at a bigcherry kernel change. Not resolved: which engine commit. Bisecting it needs engine builds between the two pins; one ABBA arm costs a build plus about 10 minutes of lease.

Raw stamp files are in the task scratch folder, not the repository.
