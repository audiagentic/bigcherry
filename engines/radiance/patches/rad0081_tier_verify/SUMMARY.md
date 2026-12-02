# rad0081_tier_verify

**Status:** validated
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
