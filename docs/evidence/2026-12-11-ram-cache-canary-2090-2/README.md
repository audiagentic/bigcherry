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

Tier failures 0, host drops 0, verify failures 0 (`to_host` 33,754 entries by then). **Discrepancy**: the engine's
`moved.promoted`, `moved.restored_tokens`, `verify_checked` and `stall.restores` counters did not move across the
resend (0 before and after), although the prefix hit and the 0.36 s first token show the history came back from the
host copy. Either the counters were read before the restore accounted (the snapshot was taken right after the reply) or
they no longer count this path; not settled here.

## qwen27b-tp3-q8 (max-model-len 8192): cannot show a restore

Prompts of 6,000 tokens against a 110,528-token pool: 14 competitors were needed to take A off the card (on_device 0,
on_host 379), but the store holds 24 linear-state snapshot slots and the competitors' snapshots evicted A's (snapshots 0,
resume_tokens 0), so the resend recomputed (cached 0, 2,354 ms; reply identical). At 8K per session a hybrid session
cannot be both pushed out of the pool and kept resumable: the slot count, not the host KV, is the limit. This is the
expected shape from the RSC30 slot model, not a regression.
