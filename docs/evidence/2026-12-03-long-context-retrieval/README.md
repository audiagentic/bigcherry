# Long-context retrieval check, qwen27b production configuration

Question: does the production 27B serving configuration retrieve facts planted anywhere in a very long prompt? Until
this check the long requests of the working sessions had only been seen to complete (valid tool calls, cache hits), not
to be correct at depth.

## Configuration under test

- Model: qwen3.8-27b IQ8R (dflash), tensor-parallel over three cards, release 2041.13.0.
- `max-model-len` 450,560, `rope-scaling: yarn:4`, `max-num-seqs: 2`, `kv-cache-dtype: bf16_i8` (the standard
  16/8 KV format, see `docs/evidence/2026-11-29-kv-bf16i8-standard`), `kv-cache-method: overlap`, host KV tier 61,440 MiB.
- The server was serving two working sessions at the same time, so the times below include queueing behind them.

## Method (`needle.py`, run unchanged)

Real repository documents are concatenated to a target size (about 4 characters per token requested; the real count is
what the server reports as `input_tokens`). Five records, each stating an eight-character random release key, are
inserted at 5, 25, 50, 75 and 95 percent depth. The prompt asks for the five keys, one per line. A run is correct per
depth when the returned key equals the planted key. One seeded prompt per size, cold cache, temperature default of the
Messages endpoint, `max_tokens` 4000.

## Results

| Target (est.) | Real input tokens | Seconds (cold) | Keys correct | Depths missed |
|---|---|---|---|---|
| 100,000 | 116,018 | 69 | 5 / 5 | none |
| 250,000 | 286,952 | 219 | 5 / 5 | none |
| 330,000 | 422,632 | 391 | 5 / 5 | none |
| 370,000 | over the window | refused | n/a | HTTP 400 context overflow, the correct refusal |

The repository text tokenises at about 3.1 characters per token, so the estimated target understates the real size by
15 to 28 percent; the real count is the one that applies.

## What this does and does not show

- Shows: exact retrieval of five planted facts at every tested depth up to 422,632 real tokens, in the standard 16/8 KV
  format, with a refused (not corrupted) request beyond the window.
- Does not show: reasoning over several facts, retrieval of near-duplicate or paraphrased facts, behaviour over repeated
  seeds (one seed per size), or the effect of the 8/8 KV format. 8/8 was not measured; the owner decided to keep 16/8.
- Related observations from the same sessions, not part of this check: cold prefill of a 300K to 344K token prompt takes
  about 160 to 205 s (about 1,500 to 2,000 tokens/s); a client that receives no bytes for 300 s aborts the request, which
  the experimental stream keepalive patch (rad0095) addresses; output length including thinking reached 25,277 of the
  32,000 token default (24,690 thinking), so the 27B sessions now run with a 64,000 token output limit so that
  compaction summaries fit.
