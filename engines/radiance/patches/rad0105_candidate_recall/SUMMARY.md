# rad0105_candidate_recall

**Status:** untested
**Plan item:** ENG14/ENG13/ENG17

## Summary

Adds an opt-in, default-off DFlash2 candidate-recall diagnostic for matched-context tree-verification analysis. The query-phase probe reuses Radiance binary dumping to record candidate token IDs and unary logits; a target join logs proposed and sampled token IDs only along the accepted prefix through the first mismatch.

## Outcome

The offline candidate-recall analyser has seven card-free unit tests. No GPU capture, native build or production throughput and acceptance qualification is claimed. The recorded unary logits are heuristic candidate scores, not fully corrected DFlash2 selector scores.

## Detail

Only experiment `qwen4-candidate-recall` selects this patch. Selection alone does not activate collection: `RADIANCE_CANDIDATE_RECALL=1` enables the guarded probe, and `RADIANCE_DUMP_BUF` explicitly requests candidate buffers. If the flag is set but no buffer is requested, capture and per-step target logging are still disabled. At INFO level the dump path permits only `df_cand`, `df_unary` and `dflash_tokens`, not prompts or activations; target lines contain token IDs and step/position metadata. With the flag unset, the patch performs only a cached boolean guard in the acceptance path, with no additional dumps, synchronization, allocations or diagnostic logs. Captured runs perturb timing and must not be used for throughput measurement. See `tools/lab/radiance/CANDIDATE_RECALL.md`.
