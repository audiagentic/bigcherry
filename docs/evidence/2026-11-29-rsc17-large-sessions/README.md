# RSC17 step 3: sessions larger than one KV pool share, and a --max-model-len above the pool

Question: what stops a very large session on `qwen27b-tp3` (Qwen3.8 27B IQ8R, fp8 KV, DFlash2, 8 sequences, two
gfx1100 and one gfx1201, stock power), and after removing the minimum-KV refusal, does start-up report what the cache
holds and refuse only what cannot fit?

Times are AEDT, 29 November 2026. Every arm took its own short gpu lease. Figures are in `summary.json`.

## Before (installed bc-radiance-2030.8.1, no code change)

- `max-model-len` 524288 starts. One session of 515,407 prompt tokens plus 256 generated completes (08:17 to 08:26):
  TTFT 510.1 s (about 1,010 prompt tokens/s), decode 46.99 ms/step, 3.12 tokens/step, no preemption. Every rank pages
  1,437,791 tokens; the pool reaches 2.7 sessions.
- `max-model-len` 1048576 is refused while measuring: `live claimable bytes cannot hold the calibrated KV backing and
  measured expert floor`. The refusal is BigCherry's: one full session did not fit the common KV split.

## Change

- `refit_serving_pools` and the admission check require no amount of KV. One full session and the calibrated backing
  fraction (`kv_backing_floor.fraction_ppm`) are still what the KV share is raised toward, as far as the experts can
  give above their floor. Static weights, the expert floor and staging still have to fit. When one oversized session
  took the experts below their floor in the engine's split, the refit gives the floor back.
- KV bytes per token are rounded up. One session's KV is 16,384 bytes per token plus 679 MiB of per-sequence state on
  this layout, so the former exact-division requirement refused most values: 2097152 failed on it in the first
  candidate. It divides at 262144 and 524288, where the figure is unchanged.
- rad0074 prints a `kv capacity:` line per rank and one for the pool; `bc-serve` repeats them at `running`.
- The upstream engine already refuses a prompt the pool cannot hold, before any prefill. That is unchanged.

## Live (candidate: lane build with experiment `session-beyond-pool`)

| `max-model-len` | start | KV capacity, tokens (every rank) | one-session limit | check |
|---|---|---|---|---|
| 1048576 | yes | 1,428,496 (1.36 sessions) | 1,048,576 | canary correct, 11,950-token prompt completes |
| 1400000 | yes | 1,422,288 (1.02 sessions) | 1,400,000 | canary correct, 11,950-token prompt completes |
| 2097152 | yes | 1,407,536 | 1,407,536 (warned) | 1,500,000-token prompt: HTTP 400 `context_length_exceeded` naming 1407536 in 0.2 s; next request normal |

- The capacity falls a little as `max-model-len` rises (the engine's arena grows: 687.62 MiB per XTX rank at 524288,
  815.62 MiB at 1048576). From 524288 to 2097152 it falls from 1,437,791 to 1,407,536 tokens (2.1%). Pinned
  checkpoint memory did not grow per slot (149.62 MiB; 12.86 GiB for 88 slots at 1048576).
- Rank ledger at 1048576: XTX ranks 0 and 1 keep 126.98 MiB, the R9700 rank 98.73 MiB (limiting). The ledger is
  printed by the measuring start's engine log.
- Past 262,144 positions the model is outside its training context and the engine says so. Quality there was not
  measured. A session near the pool's full size was not run.

## Shipped allocations are unchanged (card-free)

The old and new `refit_serving_pools` were compiled side by side and run on the 108 unique split inputs of the stored
measured plans, and on a sweep of 43,200 perturbations of them, at 0, 500000 and 600000 ppm. In every case where the
old code produced a split, the new code produced the same four figures (0 differences). Cases the old code refused and
the new one starts: 5 stored (at 500000 and 600000) and 3,231 to 7,329 in the sweep. None the other way.
`vram_budget` is not patched.

## Not built: a `max` value for `max-model-len`

It is not a small change. The engine uses `max-model-len` before the KV pool is carved (the pool ceiling
`sequences x max-model-len`, the one-session claim, step staging tables and checkpoint slot count; upstream's 0 means
the training context). A pool-derived limit would have to be resolved after the carve. BigCherry also needs a numeric
`service.max_context` through the manifest, plan cache, measurement and contract (about 20 source files). Set a number
and read the `kv capacity:` line instead.

## Installed release: three-card TP3

Installed bc-radiance 2030.10.0 (`bin/radiance` sha256 `f1df1cb24c415a97`, with rad0074 in production), 29 November
2026, 12:10 AEDT. `bc-serve serve qwen27b-tp3-long-q8` with the bf16_i8 config and a native YAML copy that changes the
port and `stock` power only. The start answered and served 1 and 4 streams of 32,000-token prompts. Its `bc-serve`
output:

```
kv capacity: rank 0 (card 0): 942016 tokens in 11.91 GiB of KV cache
kv capacity: rank 1 (card 1): 942016 tokens in 11.91 GiB of KV cache
kv capacity: rank 2 (card 2): 942016 tokens in 22.67 GiB of KV cache
kv capacity: 942016 tokens in all, 3.59 sessions of --max-model-len 262144; one session is limited to --max-model-len
```
