# rad0096_h13_fixture_bridge

**Status:** untested
**Plan item:** KAB06

## Summary

Opt-in exact-byte native replay and guarded frozen timing for the fixed H13 W4 gate/up
cell, selected only by experiment.h13-fixture-bridge on the unchanged ABI46 pin.

## Outcome

Binds canonical BF16, original H04 routes, converted operands and selected W4 planes.
Uses the existing layout once per entry; rejects malformed or changed payloads,
failed/partial/unchecked output and changed immutable bytes. Full BF16 output publishes
only after one checked row and requested timing checks succeed. Frozen timing disables
redraw and rotation. Transport success remains distinct from independent numerical
oracle admission. Host tests, source mutations and independent composition are the
available proof; the patch remains untested for staged native/device qualification.

## Detail

See README.md for materialization policy, host commands, timing scope and pilot gates.

## Upstream

Local KAB06 diagnostic; no production recipe or source pin change.
