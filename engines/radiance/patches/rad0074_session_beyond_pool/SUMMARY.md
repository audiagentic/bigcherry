# rad0074: start-up reports what the KV cache holds (RSC17)

**Status:** validated
**Plan item:** RSC17/RSC55

## Summary

BigCherry no longer refuses a start whose KV pool is smaller than one `--max-model-len` session (admission change in
`components/serving`, rad0011). The engine already refuses a prompt the pool cannot hold, with a context-length error
that names the figure, and fails a reply that outgrows it with `kv_exhausted`. This patch adds the figure to size
`max-model-len` from: after the carve, one `kv capacity:` line per rank with the tokens and bytes of its KV cache, and
one line for the pool as a whole: the most one session can hold when that is below `--max-model-len`, else how many
such sessions it holds. `bc-serve` repeats these lines when the session reaches `running`.

## Outcome

Untested.

## Detail

One insertion in `core/engine_bringup.cpp` after the engine's own "the cache can grow to" line, from the same carved
plans. It adds no per-step work. A rank's token count is the smallest over its full paged groups; a fixed window bounds
history, not capacity. The pool is shared by all sessions, so one session alone can reach the total.
