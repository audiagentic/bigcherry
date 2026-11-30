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

## Lock check after the review hardening (2026-12-01, head bdc7e668d)

After the reviews, every call to a cache method is made under the scheduler lock, including the victim plan (before,
it held only the tier mutex while a cancel on a server thread could ask the method for a reclaim plan). Checked on
three cards with the tier-offload build at `bdc7e668d`, an 8 GiB host tier and `kv-tier-verify: sample`:

- Four fills, then four rounds beside normal load of: a disconnect in prefill, two in decode, four stop-string
  requests. 12 requests ended `finish=abort`; every other request returned; a short request after each round answered
  in 0.15-0.16 s.
- Host drops (the victim plan ran): 5,089 after the fills, 27,588 after the cancel rounds, 28,356 at the end.
- `failures` 0, `rebind_lost` 0, `verify_checked` 708 / `verify_failed` 0. Restore of 60,416 tokens (3,777 entries
  promoted) with the same reply ids; 2.86 s against 2.26 s from VRAM (not a benefit measurement). `bc-serve stop`
  exited 0, and the engine log has no error lines.
- Not shown: how many cancels reached a reclaim plan on a server thread, or a forced overlap with a victim plan. The
  check shows the locked path running under cancel load without deadlock or stall.

Client log: `lock-check-client.log.txt`. Run folder: `<dev-root>/tmp/bigcherry/rsc30/gpu/out/lock1`.
