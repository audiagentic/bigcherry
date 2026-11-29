# VTP59: boundary and arrival screen of the 4096-token step, and Flash-Next's effective scheduler settings

29 November 2026, bc-radiance 2030.11.1, `stock` power, prefix cache default, bf16_i8 KV. The short-class setting that
shipped on 28 November (`max-num-batched-tokens` 4096; on two cards also `pipelined-prefill: on`, minimum 256 rows),
against the previous one (2048, pipeline as default), on `qwen27b-tp3-q8` and `qwen27b-2xtx`. Each layout ran the order
old, new, new, old, one start and one gpu lease an arm. A restart interrupted TP3's fourth arm; it was discarded and run
again.

`screen.py.txt` sends token-id prompts of exact length at temperature 0 with `ignore_eos`:

- 64 to 1024 tokens at 8 streams; 2047, 2048, 2049 (the old step), 4095, 4096, 4097 (the new step and the checkpoint
  interval) and 6144 at 1, 4 and 8 streams; a ninth request over the 8-session limit; 4096x8 with 32 and 512 output
  tokens; 1024x6 with 1024.
- Arrivals: four 256-token prompts arriving while a 7000-token prompt prefills; a 7000-token prompt arriving beside four
  decoders; eight 4096-token prompts 0.25 s apart; one request cancelled by a 1.5 s client timeout (before its first
  token) and one after 20 stream events, then eight new ones; a 4096-token shared prefix, cold then warm.

All 37 cells of every arm completed with the exact prompt and output token counts, and no request was preempted.

## Result

A difference counts when both repeats of one setting lie outside both repeats of the other. Limits are VTP59's from
28 November: no workload over 3% slower, p95 event gap not over 10% higher, maximum first-token time not higher.
`summary.json` has every cell.

| Of 37 cells | TP3 better | TP3 worse | TP2 better | TP2 worse |
|---|---:|---:|---:|---:|
| Output t/s, beyond 3% | 23 | 1 | 33 | 0 |
| Maximum first-token time | 33 | 1 | 35 | 1 |
| p95 event gap, beyond 10% | 4 | 5 | 5 | 3 |
| **Longest event gap, beyond 10%** | 1 | **30** | 1 | **29** |

Cells in neither column are level or within the limit. For TP2 throughput, 256x8 reads 7.6% lower on the mean with
overlapping repeats.

Regressions, classified:

- **Longest single stall: the consistent cost.** Over the cells whose old maximum gap exceeds 0.5 s, the median goes
  from 0.86 to 1.55 s on TP3 (largest 1.02 to 2.08 s) and from 0.97 to 1.53 s on TP2 (largest 1.09 to 1.70 s). This is
  what a stream already decoding waits while a larger prefill step runs. It was not among the limits used when 4096 was
  chosen: the p95 gap does not see it.
- p95 gap, TP3: 4097x8 24.9 to 41.5 ms (+67%), 4096x8 with 32 output +32%, 1024x6 with 1024 output +45%, 6144x8 +12%,
  after cancellation +23%. TP2: after cancellation +23%, staggered 8x4096 +26%, 6144x4 +11%.
- TP3 1024x6 with 1024 output: 12.1% slower. The old setting's own repeats differ by 15% there (343.8 and 395.8 t/s),
  and the rule is met by 3 t/s, so this cell is weak.
- First-token maximum: TP3 shared-warm +1.1%, TP2 64x8 +3.3%. Small.
- Short beside long: better on both layouts for throughput and first-token time, p95 gap level; the longest gap rises on
  TP3 (0.26 to 0.43 s) and falls on TP2 (0.52 to 0.44 s).

Also seen, in every arm of both layouts and so not caused by the setting: the warm shared-prefix pass recorded **no
prefix-cache hit** (`prefix_cache_hits_total` 0; hit cuts counted with reason `no_snapshot`). The prefix was 4096 random
token ids followed by a 512-token tail of each request's own. Why was not examined.

## Flash-Next effective settings at bring-up

From `/diagnostics` of one start each at `stock` power (`summary.json`):

| Setting | `flashnext-4gpu` | `flashnext-tp2xtx` |
|---|---|---|
| max-num-batched-tokens | 2048 (authored) | 2048 (authored) |
| prefill-interleave | off (authored) | auto:1 (resolved from auto) |
| mixed-step-target-ms | off (authored) | off (default) |
| busy-prefill-chunk | auto, keeps at least 1024 tokens | auto, keeps at least 64 tokens |
| prefill-governor | arrival order | arrival order |
| pipelined-prefill | auto | auto |

Checkpoint interval 4096 and a prefill chunk of at most 2048 on both. The other Flash-Next layouts were not started.

## Not covered

Output quality (not scored here; the 28 November TP2 and TP3 scores were with fp8 KV); concurrency 2 and 6 at the
boundaries; page and speculative-row boundaries; prompts near the 8192-token session limit; KV pressure (nothing was
preempted); other topologies and Flash-Next under load.
