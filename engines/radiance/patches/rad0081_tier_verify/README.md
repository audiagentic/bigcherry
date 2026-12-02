# rad0081_tier_verify

**Status:** untested
**Plan item:** RSC26

## Summary

Nothing checked that a conversation restored from the host tier came back as it went out, except a debug environment
variable that only logged a mismatch and then served the bytes anyway. `--kv-tier-verify off|sample|all` (the model key
`kv-tier-verify:`, off by default) replaces that variable. Each rank sums the part of an entry's host slot it wrote once
the copy has landed, and sums it again before a restore reads the slot. An entry whose bytes changed fails on that rank,
so the engine drops it and the request recomputes it. It is never served. `sample` checks one host slot in 16. GET
/sessions counts `moved.verify_checked` and `moved.verify_failed`. This checks the host copy, not the transfer back into
the pool, and a 64-bit sum can miss a change.

## Outcome

Card-free: the tier transfer, config and session tests pass in a host build. Not run on cards; the cost of `all` on a
long restore is not measured.

## Detail

`core/runtime/tierexec.h`/`tierexec.cpp`: `set_verify`, one sum per host slot (bounded by the arena, keyed by the entry
it was taken for), every rank sums its own part (the leader also the replicated window), a word-wise sum instead of the
byte-wise FNV, a failed check fails the job after the transfer, and the counts go to `IdleTiers`. `core/rad_core.h`,
`core/config.cpp` (flag, help, explain), `core/engine_bringup.cpp` (passes the setting to each rank), `core/mem/kvtier.h`,
`core/server/iface.h`, `core/server/adapters.h`, `core/server/dashboard.cpp` (export), `docs/GUIDE.md`, `spec.md`,
`tests/mem_test.cpp` (a byte of one rank's part changed between copy out and restore, at one, two and three ranks and
with a replicated group; the sample skips an unsampled slot), `tests/config_test.cpp`.

### Promotion record

Tier: profile-evidence

Model: Qwen3.8-27B IQ8R (.rad), qwen27b-tp3-long-q8: TP3 over two RX 7900 XTX and an R9700, max-model-len 262144, bf16/int8 KV, drafter on, shipped power (R9700 210 W, -75 mV, -300 MHz; XTX -125 mV, 2500 MHz); the same layout scaled to max-model-len 32768 with a 58,448-token VRAM pool for the soak.
Mechanics: the measured build was main at b334c2d14 plus experiment.tier-offload (rad0076, rad0078 to rad0082, rad0084, rad0085); it built, served and ran every measurement below. The patches promoted here (rad0076, rad0078, rad0079, rad0080, rad0081, rad0082) are unchanged on main since that build except a config_test line (#2027); card-free tests and patch-lint pass on the promotion PR. rad0083 (early publication), rad0084, rad0085, rad0086 and rad0090 are not promoted.
Activation: the engine log states the tier ("kv tiers: a session's linear state is saved to host memory") and the cache method; /sessions counters show copies to host, restores (stall.restores, restored_tokens, promoted) and, with kv-tier-verify all, verify_checked in every on-card run; in the production config the method is overlap and the host tier is 61,440 MiB.
Identity: restore correctness at stock power and at XTX-only efficient power (full size: a 231,552-token and five 40,960-token sessions pushed off the card by 960K tokens of competitors; six restores, 436,352 tokens restored, 82,428 verify checks, 0 failed): every later turn identical to the tier-off reference at equal cached counts (72 of 72 turns in each run). Replies of concurrent runs are not bit-identical across runs (batch composition) and that is not claimed.
A/B: reuse-pressure-72, order off, overlap, overlap, off, verify off in the overlap arms, run records f724a641c1001d698213918a7f74fe28d9234b483da565b7ae7dfbf00d5652fa (off), facd1b0ba82adf530176f348d55c5015ebf8816d006c8a0e42dc8aedcea9bce3 and 242b18d70939d93ca053cbadbe02ff416e3f1f74882dd3fcd3c741578d49db85 (overlap), c67b73f7160a21e409c13110ee5fb0b626e19fa3c09fdf13ff9349763ac13eda (off): returning conversations first token p50 60.4 and 59.0 s to 1.25 s, p95 143.7 and 134.9 s to 1.80 s, prefill tokens computed 984,267 to 20,811, decode step p50 28.39 to 28.11 ms, p95 inside the spread, p99 about 6 ms higher with the tier on (cause not shown). Scaled soak, 8 segments with kv-tier-verify all: 600 returns, 434 restores, 1,209,471 verify checks, 0 failed, 0 engine errors, swap-out at most 8 MiB, recall right on 591 of 600 returns, the other 9 the same on cold and restored prompts. Limits: decode p99 +6 ms unexplained; the soak is scaled (a 58K-token pool and an 8 GiB tier), the full-size runs pinned 61,440 MiB, never the 98 GiB an unbounded working set would ask; the speed runs had verify off, the production config has it off; this host is a single machine and the copy pacing and early publication follow-ups (RSC31) are not part of this promotion.
