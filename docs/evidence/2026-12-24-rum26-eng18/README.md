# RUM26 step 4 and ENG18 step 3 retirement review

The serving team lead requested retirement after checking consumers. The
review uses BigCherry 4b7807a3d and Radiance v2.12.1
(`60883f8843138c6ba481adb0039cfbe724a920be`). Both local experiments
are abandoned. Each moves unchanged from active `untested` to archived
`untested`. Neither has an external source status, validation file,
qualifying campaign or production patch set. Before the move,
`patch-verify-evidence` returned `not-required` for both. Neither has
requirements, conflicts or dependents. Any new proposal needs a new patch
identity and qualification.

## Selected weights

[rad0092_selected_load](../../../engines/radiance/patches/archive/rad0092_selected_load/SUMMARY.md)
had implementation digest `492ed0692e57ae3778a755639eea08f8535b0e299d48294fbf950e34ee0618d2`.
Only the `selected-load` experiment enabled it. RUM26 excludes selected
weight materialization. The completed RUM19 Qwen4 native expert
contract was the one remaining lab consumer. Its local `selected_load`
includes `selected_load.h` and calls `materialize_selected_container`.
[Preserve the probe with the experiment](../../../engines/radiance/patches/archive/rad0092_selected_load/tests/qwen4-native-expert-contract/README.md).
Its results remain in [RUM19](../../planning/completed/patching-radiance-upstream/RUM19.md).
No production caller uses it. The rad0094 CMake anchor accepted an
optional F2 test target. Remove that alternative and retain the independent
F1 target and unknown-target rejection. Keep rad0102 device-table claims.

## Managed stream keepalives

[rad0095_stream_keepalive](../../../engines/radiance/patches/archive/rad0095_stream_keepalive/SUMMARY.md)
had implementation digest `f77d3f5c348f281dfc97ef2d17c26ba0821b13bdd51cea0bb3e0ca2c72a41f7a`.
Only the `stream-keepalive` experiment enabled it. Line numbers use the upstream Git tag before composition. The source path follows.

1. rad0070 inserts `bc_serving_managed_bind(&fleet)` before the check branch
   in `core/main.cpp`. It binds a single model and returns control to the
   native entry. Online serving calls `rad::fleet::run(fleet)` at line 72.
2. `core/fleet/fleet.cpp` constructs the front with the fleet interval at
   line 831 and calls `front_.run()` at line 5060. The default is 10,000 ms
   in `core/fleet/config.h`. The managed config still rejects an override.
3. `core/server/front.cpp` wraps open streams at line 1606 and waiting
   streams at lines 1598 and 1666. The wrapper at line 81 sends SSE comments.
   Named Anthropic ping events remain unique to the abandoned experiment.
   There is no live proxy or client timeout claim here.

## Card-free checks

The Radiance patch graph and patch lint passed (lint warnings remain).
The registry, recipe, patch catalog, rad0094 and component coupling tests
passed, 100 tests and 17 subtests. The production patch set is unchanged.
