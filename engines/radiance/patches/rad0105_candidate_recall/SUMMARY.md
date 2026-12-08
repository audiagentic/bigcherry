# rad0105_candidate_recall

**Status:** untested
**Plan item:** ENG14/ENG13/ENG17

## Summary

Adds an opt-in, default-off DFlash2 candidate-recall diagnostic for matched-context tree-verification analysis. The query-phase probe reuses Radiance binary dumping to record candidate token IDs and unary logits; a target join logs proposed and sampled token IDs only along the accepted prefix through the first mismatch.

## Outcome

The offline candidate-recall analyser has seven card-free unit tests. No GPU capture, native build or production throughput and acceptance qualification is claimed. The recorded unary logits are heuristic candidate scores, not fully corrected DFlash2 selector scores.

## Detail

Only experiment `qwen4-candidate-recall` selects this patch. Selection alone does not activate collection: `RADIANCE_CANDIDATE_RECALL=1` enables the guarded probe, and `RADIANCE_DUMP_BUF` explicitly requests candidate buffers. If the flag is set but no buffer is requested, capture and per-step target logging are still disabled. At INFO level the dump path permits only `df_cand`, `df_unary` and `dflash_tokens`, not prompts or activations; target lines contain token IDs and step/position metadata. With the flag unset, the patch performs only a cached boolean guard in the acceptance path, with no additional dumps, synchronization, allocations or diagnostic logs. Captured runs perturb timing and must not be used for throughput measurement. See `tools/lab/radiance/CANDIDATE_RECALL.md`.

Only `experiment.qwen4-candidate-recall` selects this patch. The production
source and an ordinary build are unchanged. Both
`RADIANCE_CANDIDATE_RECALL=1` and a nonempty `RADIANCE_DUMP_BUF`
request are needed to activate capture; either absent means off.

Radiance already has an on-demand binary buffer dump facility in
`core/engine_probe.cpp`. This patch reuses its device-to-host copying,
buffer-name resolution and binary files **after each DFlash2 query pass**.
At INFO logging, only `df_cand` (global candidate IDs), `df_unary` (unary
candidate logits) and `dflash_tokens` (selector's proposal) are allowed,
and only when the opt-in environment flag is set. No prompt text or prompt
tokens are copied or logged by this mode. Enable it with
`RADIANCE_DUMP_BUF=df_cand:3,df_unary:3,dflash_tokens` (replace 3 with
the model's configured drafting depth) and `RADIANCE_DUMP_DIR` pointing at
an existing, private output directory. Leave `RADIANCE_LOG=info`, not
`trace`: the upstream TRACE path logs prompt IDs.

The tiny target join in `collect_step` emits a `candidate-recall`
header with per-step sequence, depth, accepted count and draft proposal,
then a `candidate-recall-pos` line with the sampled target token at
each position reached on the **accepted prefix**, including the first
mismatch. Subsequent target rows are off-context and intentionally omitted.
At most one active sequence and fixed, linear, unshortened DFlash2 should
be used for the initial binary join. The analyser rejects a missing or
ambiguous preceding query/proposal; it never guesses missing positions.

When off (including when no dump buffer is requested), no new buffer,
copy, synchronization, file, event or log is created. One cached flag
test in the acceptance path and an early return
in the existing dump path are the only additions. With capture enabled,
synchronous per-query binary buffer dumps perturb timing; measure decode
time in a separate **untraced** run. The captured `df_unary` logits are
not the fully corrected selector scores (`df_hp` and codebooks contribute
contextual pairwise scores), so using them to rank alternative leaves
is only a heuristic proxy, **not an exact tree acceptance estimator**.

See `tools/lab/radiance/CANDIDATE_RECALL.md` for capture, conversion,
offline analysis, break-even conventions and their limitations.
