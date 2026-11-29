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
