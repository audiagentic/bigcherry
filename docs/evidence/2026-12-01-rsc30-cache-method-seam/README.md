# RSC30 slice 1: the cache-method seam

2026-12-01. Plan RSC30, design `docs/design/radiance-kv-cache-methods.md`. Patch `rad0082_kv_cache_method` in
`experiment.tier-offload`.

## Behaviour unchanged (no GPU)

- `bc_kv_cache_trace_test` drives the tier and the prefix cache through ten recorded workloads over the host backend.
  The fixtures (`engines/radiance/components/kv-cache/tests/golden/`) were recorded from Radiance 2.4.1 with
  `rad0076` and `rad0078`-`rad0081`, before the seam; the seamed engine matches all ten. They cover: 2104 copies
  landed, 291 failed copies, 67 failed batches, 415 doomed reports, 121 host drops, 1445 copies held back,
  664 restores (112 failed, 41 cut, 6 declined), 20 flushes, 5 loan stragglers and 113 expiries.
- Five deliberate changes to the pre-seam code (requeue order, victim choice, the full-arena flag, trim evicting,
  stragglers kept) each made the trace test fail.
- Engine `mem_test`: 228 cases pass before and after the seam (with the test plugin `radtest_rows` built).

## Start check (three cards: two gfx1100, one gfx1201)

Config: `qwen27b-tp3-long-q8` with `host-kv-mib: auto`, `kv-tier-verify: sample` and `kv-cache-method: copy-all` set in
a copy; no shipped config turns the tier on. One run: a 60K-token conversation is pushed out of VRAM by two ~97K ones
and returns.

- `/sessions` reports `cache_method: copy-all`; the engine log and the stored serving plan carry the same name.
- The return reused the same 60416 tokens as the conversation that stayed in VRAM and gave the same reply token ids;
  708 sampled host entries verified, none failed; no transfer failures (`restore-verdict.json.txt`,
  `sessions-tier.json.txt`).
- This is a start check, not a benefit measurement: one run, no same-build off arm.

An unknown name is refused (`--kv-cache-method takes copy-all, not 'nope'`); a production build, without the seam,
refuses the key as unknown and starts unchanged when it is not set.
