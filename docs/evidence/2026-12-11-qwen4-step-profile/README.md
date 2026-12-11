# Qwen4 whole-helper: where the step goes (engine per-op timing, bc-radiance 2090.3.0)

Question: per-category split of the Qwen4 IQ8R whole-helper decode step (13.4 to 13.5 ms/step unprofiled, 2.78 tokens a step,
DFlash2 drafting on). Arm: the Qwen4 whole-helper config (2 gfx1100 ranks, one gfx1201 helper, expert-split 128,128), stored
derived heat, stock power, prequeue auto, one stream (300-token prompt, 256 generated), `--profile-ops` on.

Method note. `rocprofv3 --attach` is refused in this container (ptrace_scope 1: PTRACE_SEIZE of a non-child fails), and the
engine launched under `rocprofv3 --kernel-trace` failed the start canary (no HTTP reply), so the engine's own per-op timing is
used. It restores synchronisations: this run's step was **22.3 ms** (not 13.4), 97 decode steps, acceptance 0.546, 2.64
tokens/step, so the table gives shares and per-op costs, not the production step. Device event pairs per op, summed from the
engine's cumulative table at the last dump (210 steps), per rank, divided by steps:

| category (ms of op time per step, profiled) | rank 0 | rank 1 | share |
|---|---:|---:|---:|
| MoE expert GEMM (engine rank, `moe_gemm_q`) | 6.12 | 5.71 | 25% |
| dense projection GEMMs (`gemm_nt_q`) | 4.19 | 4.14 | 18% |
| hc kernels (`hc_enter`, `hc_read`, ...) | 4.00 | 3.95 | 17% |
| all-reduce + `ar_gather_hc_write` | 3.23 | 3.79 | 15% |
| other (quant, prefetch, misc) | 2.12 | 2.13 | 9% |
| GDN / linear attention | 1.54 | 1.52 | 6.5% |
| attention (+ qkv/norm/rope/qsa) | 1.17 | 1.16 | 5% |
| MoE route / mailbox / router | 0.95 | 0.97 | 4% |
| logits GEMM | 0.33 | 0.33 | 1.4% |
| embedding | 0.07 | 0.05 | 0.2% |
| **sum of op times** | **23.7** | **23.8** | |

Reading: the op sum (23.7) exceeds the profiled step (22.3) because ops on different lanes overlap; the helper's expert
GEMMs and the host side are not device ops of the engine rank, so they appear only as time the engine waits (the
`moe_mailbox_add` rows, 4 calls of about 1.6 ms in a 66-step dump) and are not separable here. The expert GEMM, dense
projections and hc kernels are 60% of the engine ranks' op time; all-reduce is 15% and rank 1 pays 0.56 ms/step more for it than
rank 0 (it waits on rank 0). Not done: the dispatch-stamp split of gaps between ops, and a helper-side kernel list (needs a
profiler that can attach or wrap the helper; both are blocked as above). `perop-final.json` holds the table.
