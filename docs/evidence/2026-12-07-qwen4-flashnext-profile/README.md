# Qwen4-35B-A3B and Flash-Next: where a decode step goes (2026-12-07 AEDT)

Release 2050.7.0, one start per arm on the shipped layouts' shape, single runs, no repeat; `--profile-ops` arms add per-op syncs, so
they run slower than unprofiled ones and only the shares are read. Tool: `tools/lab/radiance/profile_diff.py` (first and last
cumulative dumps of each rank).

## Layouts

- Qwen4 iq8r-df2: `flashnext-tp2xtx-r9700` shape (tp 2 on the two 7900 XTX, the R9700 the one remote-MoE helper), `num-speculative-tokens` 7
  (bc-serve refuses `auto` for a native config; depth 5 does not start: the architecture declare returns unsupported),
  kv-cache-dtype i8, max-num-seqs 16, max-model-len 65536; the owner derives 128 checkpoint slots. The helper's heat seed is Qwen4's own,
  inverted from one earlier small-workload run (2.4 M routes), not a mixed-workload recording.
- Flash-Next 4-GPU: the shipped `flashnext-4gpu` (R9700 engine, XTX pair and 6900 XT as helpers).

## Decode, 1 stream

| | tok/s (aggregate) | engine tok/s | step | draft acceptance |
|---|---|---|---|---|
| Qwen4, depth 7 | 88.9 | 98.1 | 43 ms | 0.34 |
| Qwen4, depth 3 | 82.7 | 90.8 | | |
| Qwen4, depth 7, profiled | 74.1 | 81.3 | 40 ms | 0.33 |
| Flash-Next 4-GPU, profiled | 90.4 | 106.2 | 30.7 ms | 0.76 |

The earlier Qwen4 run at 64.3 tok/s (Flash-Next's depth and heat file) is not a performance reference.

## Where Qwen4's step goes (rank 0; rank 1 within 1 to 3%)

| share | op | per call | calls a step |
|---|---|---|---|
| 27.0% | `moe_mailbox_inject` | 262 us | 40 |
| 26.1% | `ar_gather_hc_write` | 254 us | 40 |
| 11.1% | `hc_read` | 53 us | about 80 |
| 7.9% | `gemm_nt_q` | 14 us | about 225 |
| 2.8% | `moe_gemm_q` (the 4% resident experts) | 13 us | 80 |
| 2.5% | `gdn_conv_recurrent_update_had` | 33 us | 30 |
| 2.5% | `moe_mailbox_publish` | 24 us | 40 |
| 2.3% | `prefetch` | 11 us | 80 |
| 2.2% | `ar_hc_write` | 21 us | 40 |
| 2.0% | `all_reduce` | 63 us | 12 |

`attn_paged` is 0.9% and `gemm_nt` 1.9%. The helper round trip (dispatch, wait, combine with the 2-rank host-memory reduction)
is one inject and one combine per layer, 515 us a layer on 40 layers, 53% of the step. It is serial per layer: the next layer's
router needs this layer's output. What the engine can do between inject and combine in the same layer is `moe_gemm_q` on the
resident experts (13 us a call), the gated quantiser (7 us) and the prefetch (11 us): under 50 us against about 500.

## Flash-Next 4-GPU, same view

| share | op | per call |
|---|---|---|
| 27.9% | `gemm_nt_q` | 34 us |
| 25.6% | `moe_mailbox_add` (wait for the helpers, add) | 144 us, 43 a step |
| 9.5% | `hc_read` | 26 us |
| 6.5% | `moe_gemm_q` | 18 us |
| 6.0% | `moe_mailbox_publish` | 34 us |

The helper wait is 144 us a layer here against 515 us (inject plus combine) on Qwen4, on a single engine rank with no cross-rank
reduction. Qwen4's combine kernel also carries the 2-rank host-memory reduction, so its 254 us is not all helper wait; the profile
does not split them.

## Qwen4 prefill (7k and 28k prompts)

7001 tokens in 1.91 s (3665 tok/s) and 28001 tokens in 5.83 s (4800 tok/s) at depth 7. The profile window of that arm is short (426 ms), so the shares
are indicative only: `all_reduce` 26% (1.19 ms a call), `moe_mailbox_add` 18% (0.98 ms a call), `hc_read` 13%.

## Helper (R9700), from its own log over the decode and prefill runs

14,960 requests, 17.1 M routes, 12.2 s of GPU compute (817 us a request on average, large-lane included). It owns 9838 of 10,240
experts (96%); about 400 stay resident on the XTX pair.

## Not measured

The split of the per-layer 515 us into mailbox hops, helper compute and engine-side combine. The lab trace that would give it
(`R3_MOE_WORKER_TRACE`, manifest `experiment.diagnostics.lanes.trace_level`) is not reachable on this release: `bc-serve --lab-experiment` accepts only a
forced placement schedule, and `--set` has no key for it.
