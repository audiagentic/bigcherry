# rad0076: KV tier kernels for each rank's card (RSC21)

**Status:** untested
**Plan item:** RSC21/VTP14

## Summary

On a rig with two GPU architectures the engine turned the host and disk KV tiers off at start
(`kv tiers: no device gather/scatter for group 1 at a 12544-byte fragment`). The copy kernels existed for every card.
`TierExec::configure` asked for them without naming a rank, and with rad0016 such a question takes only a kernel that
every rank's card runs; on this rig each kernel library runs on part of the ranks. The configure call now carries the
rank number, and both lookups use it.

## Outcome

Run on cards 2026-11-30 (`docs/evidence/2026-11-30-rsc21-tier-restore`): on the mixed-GPU config the host tier stays on
and conversations are restored (first reply after each restore identical to a VRAM-resumed one; later turns not
claimed; no block checksum). One run with the tier on beside a decoding request hung the GPUs under efficient power;
the cause is not established. Not promoted. The original failure is in `docs/evidence/2026-11-29-rsc21-host-tier-off`.

## Detail

- `core/engine_bringup.cpp` passes the rank's index; `core/runtime/tierexec.cpp` passes it to both `resolve` calls.
  No kernel changes. With no rank list (one architecture) rad0016 applies no filter, so that path is unchanged.
- `tests/mem_test.cpp` passes each executor's rank. `tests/bc_rank_devices_test.cpp` gains a case with two test
  libraries that each run on part of the ranks: a question for no rank resolves nothing, and each rank resolves its own.
- Card-free proof (2026-11-29): a host build without ROCm (`RAD_BUILD_TESTS=ON`) of the pinned source with the serving
  patches and this one; `bc_rank_devices_test` (the new case included), `mem_test` and `plugin_test` pass. No C++ test
  runs `TierExec` itself under a split rank mask; the patch test checks its two lookups and the engine's call.
- Not shown by this patch: that a conversation moves to host memory and back correctly on a mixed rig, or what that
  copy does to running requests. A further mixed-rig limit may sit behind this one.

### Promotion record

Tier: profile-evidence

Model: Qwen3.8-27B IQ8R (.rad), qwen27b-tp3-long-q8: TP3 over two RX 7900 XTX and an R9700, max-model-len 262144, bf16/int8 KV, drafter on, shipped power (R9700 210 W, -75 mV, -300 MHz; XTX -125 mV, 2500 MHz); the same layout scaled to max-model-len 32768 with a 58,448-token VRAM pool for the soak.
Mechanics: the measured build was main at b334c2d14 plus experiment.tier-offload (rad0076, rad0078 to rad0082, rad0084, rad0085); it built, served and ran every measurement below. The patches promoted here (rad0076, rad0078, rad0079, rad0080, rad0081, rad0082) are unchanged on main since that build except a config_test line (#2027); card-free tests and patch-lint pass on the promotion PR. rad0083 (early publication), rad0084, rad0085, rad0086 and rad0090 are not promoted.
Activation: the engine log states the tier ("kv tiers: a session's linear state is saved to host memory") and the cache method; /sessions counters show copies to host, restores (stall.restores, restored_tokens, promoted) and, with kv-tier-verify all, verify_checked in every on-card run; in the production config the method is overlap and the host tier is 61,440 MiB.
Identity: restore correctness at stock power and at XTX-only efficient power (full size: a 231,552-token and five 40,960-token sessions pushed off the card by 960K tokens of competitors; six restores, 436,352 tokens restored, 82,428 verify checks, 0 failed): every later turn identical to the tier-off reference at equal cached counts (72 of 72 turns in each run). Replies of concurrent runs are not bit-identical across runs (batch composition) and that is not claimed.
A/B: reuse-pressure-72, order off, overlap, overlap, off, verify off in the overlap arms, run records f724a641c1001d698213918a7f74fe28d9234b483da565b7ae7dfbf00d5652fa (off), facd1b0ba82adf530176f348d55c5015ebf8816d006c8a0e42dc8aedcea9bce3 and 242b18d70939d93ca053cbadbe02ff416e3f1f74882dd3fcd3c741578d49db85 (overlap), c67b73f7160a21e409c13110ee5fb0b626e19fa3c09fdf13ff9349763ac13eda (off): returning conversations first token p50 60.4 and 59.0 s to 1.25 s, p95 143.7 and 134.9 s to 1.80 s, prefill tokens computed 984,267 to 20,811, decode step p50 28.39 to 28.11 ms, p95 inside the spread, p99 about 6 ms higher with the tier on (cause not shown). Scaled soak, 8 segments with kv-tier-verify all: 600 returns, 434 restores, 1,209,471 verify checks, 0 failed, 0 engine errors, swap-out at most 8 MiB, recall right on 591 of 600 returns, the other 9 the same on cold and restored prompts. Limits: decode p99 +6 ms unexplained; the soak is scaled (a 58K-token pool and an 8 GiB tier), the full-size runs pinned 61,440 MiB, never the 98 GiB an unbounded working set would ask; the speed runs had verify off, the production config has it off; this host is a single machine and the copy pacing and early publication follow-ups (RSC31) are not part of this promotion.
