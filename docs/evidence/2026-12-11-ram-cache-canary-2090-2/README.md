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

## Overwrite probe on a small-pool variant (bc-radiance-2090.3.0, `small-pool/`)

Lab variant of `qwen27b-2xtx` (two 7900 XTX): max-model-len 32,768, max-num-seqs 8 / 16 / 20 (the snapshot store holds
max-num-seqs x 9 slots), prompts of 28,000 tokens, stock power. One prompt A, then 28,000-token competitors; pool 262,144 /
248,288 / 221,872 tokens (it moves with max-num-seqs).

| run | seqs (slots) | competitors | A at the resend | resend | promoted | stall.restores |
|---|---|---|---|---|---|---|
| 1 | 8 (72) | 16 | snapshots evicted (resume_tokens 0) | cached 0, 11.1 s, identical | +1,749 | +1 |
| 2 | 16 (144) | 11 (1.35 x pool) | on_device 0, resume 27,968 | cached 27,968, 155 ms, identical | 0 | 0 |
| 3 | 20 (180) | 14 (1.9 x pool) | on_device 0, resume 27,968 | cached 27,968, 140 ms, identical | 0 | 0 |

Run 1 shows the host promotion path and its counters work: A's whole 1,754-entry host copy was promoted back to the card
(`promoted` +1,749, `stall.restores` +1), but the 72-slot store had evicted every snapshot of A, so nothing could resume
and the prompt was recomputed (cached 0, `restored_tokens` stays 0 because nothing of the restored range was reused). That
is the RSC30 candidate defect again, observed: host KV copied back past the deepest surviving snapshot, then recomputed.
Runs 2 and 3 have enough slots to keep A's snapshots, and the hit then costs 140 to 155 ms with no promotion even though
the competitors' tokens exceed the pool 1.9 times: A's given-up VRAM blocks are still intact at the resend. So the hits in
this evidence page are device hits; the counters read 0 because no host restore ran, not because they are dead.

Not shown: a hit that restores from host and resumes (promoted and restored_tokens both moving). Producing it needs the
competitors to overwrite A's blocks while its snapshots survive; with this model the snapshots of A (LRU) go before its
blocks are overwritten. A per-request engine log line saying how a hit was taken (device blocks, host run, none) would
settle each case without inference; it is not added here (it is a patch to the managed engine, a separate change).

## Restore cap confirmed on 2090.3.1 (PR 2673)

Same lab case (qwen27b-2xtx, max-model-len 32768, max-num-seqs 8, pool 262144 tokens, 28K-token conversation, 21 competitors), stock power,
bc-radiance 2090.3.1. Resend of the first conversation with no surviving snapshot: cached 0, identical reply (same sha as the first
reply), `promoted` +0 (was +1749 on 2090.2.0), `stall.restores` +0 (was +1), `restored_tokens` 0, failures 0, verify 0.
The host copy is no longer copied to the card for a recompute. The 11 s recompute stays. `small-pool/result-confirm-2090.3.1.json`.
Not run on a card: the partial-snapshot host resume (covered by the mem_test cases of rad0080).
