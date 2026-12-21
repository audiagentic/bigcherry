# Host KV cache methods

Radiance owns slots, indexing and transfers. A [method](cache_method.h)
advises the tier on writeback and reclaim. Compare the existing
[copy-all](copy_all.cpp) and [overlap](overlap.cpp) policies before
registering a new one in [the method registry](registry.cpp).

Use the [feature report](../../../../docs/guides/RADIANCE_EXTENSIONS.md#trace-a-feature-from-implementation-to-run)
to distinguish cache encoding, host capacity and prefix reuse. Test
eviction, cancellation and correct resume with fixed model and placement.
Use the [existing recorder](../recorder/README.md) for host tier counters.
