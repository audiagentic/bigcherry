# rad0079_tier_rebind_lost

**Status:** validated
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
