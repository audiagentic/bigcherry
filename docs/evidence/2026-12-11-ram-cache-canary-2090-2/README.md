# RAM-cache (host KV tier) canary on installed bc-radiance-2090.2.0

Question: after the 2.7 to 2.9 bumps, does a session pushed off the card still come back from host memory (prefix hit,
identical reply)? Last evidence before this: 2026-12-02. Stock power, one `gpu` lease per run, one request at a time,
temperature 0, tokens taken from the work-root corpus.

## qwen27b-tp3-long-q8 (the RSC30 shape): restore works

One 60,000-token prompt (A, reply 64 tokens), then 240,000-token competitors on a 939,856-token pool until A's session
shows on_device 0 and a resumable snapshot (three competitors). Row before the resend: on_device 0, on_host 3,753
blocks, snapshots 6, resume_tokens 59,968. Resend of A:

| | first send | resend |
|---|---|---|
| cached tokens | 0 | 59,968 |
| first token | 26,520 ms | 356 ms |
| reply | - | identical to the first |

Tier failures 0, host drops 0, verify failures 0 (`to_host` 33,754 entries by then). **Counters (chased card-free, then two more runs).** `moved.promoted` is counted when a host-to-device promotion
completes (`kvtier.cpp`, ToDevice), `stall.restores` where the engine times a restore (`engine.cpp`, `note_restore`),
`moved.restored_tokens` at admission from the restored ranges (`scheduler.cpp`, `host_runs`); all three are live reads of
the engine's own counters, with no cache between them and `/sessions`. `verify_checked` is 0 because `kv-tier-verify`
defaults to off in this config (expected, not a defect). So the promotion path did not run for this hit.

Two follow-up runs on the same config, same prompt: (a) pushing past the pool (A plus four 240K competitors, 1.02M tokens
against 939,856): A's row again on_device 0, on_host 3,753, resume_tokens 59,968; resend cached 59,968, first token
334 ms, identical reply, and still promoted 0, restores 0, restored_tokens 0 (`result-pushed-past-pool.json`);
(b) a probe with `/reset_prefix_cache` between the send and the resend (`result-reset-probe.json`): the reset also drops
the host copy (A's row disappears), the resend recomputed (cached 0, 26.6 s), so a reset is not a way to force a host
restore. Reading, not proven: after the tier "gives up" a session's VRAM its blocks are free but not overwritten while
the pool still has other free blocks, and the next hit takes them back without a host copy; `on_device 0` in the
sessions row means given up, not overwritten. What would settle it: a run where the competitors overwrite A's blocks
(more pressure than the pool, repeatedly, until a resend shows cached 0 and then a hit that moves `promoted`), or a
per-request line in the engine log for how a hit was taken. Until then this canary shows the tier keeps a resumable
session whose first token is 334 to 356 ms against 26.5 s cold; it does not show the host restore path itself.

## qwen27b-tp3-q8 (max-model-len 8192): cannot show a restore

Prompts of 6,000 tokens against a 110,528-token pool: 14 competitors were needed to take A off the card (on_device 0,
on_host 379), but the store holds 24 linear-state snapshot slots and the competitors' snapshots evicted A's (snapshots 0,
resume_tokens 0), so the resend recomputed (cached 0, 2,354 ms; reply identical). At 8K per session a hybrid session
cannot be both pushed out of the pool and kept resumable: the slot count, not the host KV, is the limit. This is the
expected shape from the RSC30 slot model, not a regression.
