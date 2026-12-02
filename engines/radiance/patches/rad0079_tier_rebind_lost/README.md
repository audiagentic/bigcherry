# rad0079_tier_rebind_lost

**Status:** untested
**Plan item:** RSC26

## Summary

When a restored entry's copy landed but the prefix cache could not take it back (`pc.rebind` failed in the engine's restore
callback), the blocks were released and the tier record forgotten, but the restore still answered `Whole` and the entry stayed
counted as `promoted`. The request was told its chain was whole. Likely an upstream defect. Now the restore answers `Cut` and the
loss is counted in a new `rebind_lost` counter, shown in GET /sessions as `moved.rebind_lost`, apart from transfer `failures`.

## Outcome

Card-free: the counter's test passes in a host build. Not run on cards; the engine branch itself needs a running engine.

## Detail

`core/mem/kvtier.h` (field and `note_rebind_lost`), `core/engine.cpp` (the rebind-failure branch), `core/server/iface.h`,
`core/server/adapters.h`, `core/server/dashboard.cpp` (export), `tests/mem_test.cpp` (counter test).

### Promotion record

Tier: profile-evidence

Model: Qwen3.8-27B IQ8R (.rad), qwen27b-tp3-long-q8: TP3 over two RX 7900 XTX and an R9700, max-model-len 262144, bf16/int8 KV, drafter on, shipped power (R9700 210 W, -75 mV, -300 MHz; XTX -125 mV, 2500 MHz); the same layout scaled to max-model-len 32768 with a 58,448-token VRAM pool for the soak.
Mechanics: the measured build was main at b334c2d14 plus experiment.tier-offload (rad0076, rad0078 to rad0082, rad0084, rad0085); it built, served and ran every measurement below. The patches promoted here (rad0076, rad0078, rad0079, rad0080, rad0081, rad0082) are unchanged on main since that build except a config_test line (#2027); card-free tests and patch-lint pass on the promotion PR. rad0083 (early publication), rad0084, rad0085, rad0086 and rad0090 are not promoted.
Activation: the engine log states the tier ("kv tiers: a session's linear state is saved to host memory") and the cache method; /sessions counters show copies to host, restores (stall.restores, restored_tokens, promoted) and, with kv-tier-verify all, verify_checked in every on-card run; in the production config the method is overlap and the host tier is 61,440 MiB.
Identity: restore correctness at stock power and at XTX-only efficient power (full size: a 231,552-token and five 40,960-token sessions pushed off the card by 960K tokens of competitors; six restores, 436,352 tokens restored, 82,428 verify checks, 0 failed): every later turn identical to the tier-off reference at equal cached counts (72 of 72 turns in each run). Replies of concurrent runs are not bit-identical across runs (batch composition) and that is not claimed.
A/B: reuse-pressure-72, order off, overlap, overlap, off, verify off in the overlap arms, run records f724a641c1001d698213918a7f74fe28d9234b483da565b7ae7dfbf00d5652fa (off), facd1b0ba82adf530176f348d55c5015ebf8816d006c8a0e42dc8aedcea9bce3 and 242b18d70939d93ca053cbadbe02ff416e3f1f74882dd3fcd3c741578d49db85 (overlap), c67b73f7160a21e409c13110ee5fb0b626e19fa3c09fdf13ff9349763ac13eda (off): returning conversations first token p50 60.4 and 59.0 s to 1.25 s, p95 143.7 and 134.9 s to 1.80 s, prefill tokens computed 984,267 to 20,811, decode step p50 28.39 to 28.11 ms, p95 inside the spread, p99 about 6 ms higher with the tier on (cause not shown). Scaled soak, 8 segments with kv-tier-verify all: 600 returns, 434 restores, 1,209,471 verify checks, 0 failed, 0 engine errors, swap-out at most 8 MiB, recall right on 591 of 600 returns, the other 9 the same on cold and restored prompts. Limits: decode p99 +6 ms unexplained; the soak is scaled (a 58K-token pool and an 8 GiB tier), the full-size runs pinned 61,440 MiB, never the 98 GiB an unbounded working set would ask; the speed runs had verify off, the production config has it off; this host is a single machine and the copy pacing and early publication follow-ups (RSC31) are not part of this promotion.
