# Host KV cache methods

Radiance owns slots, indexing and transfers. A [method](cache_method.h)
advises the tier on writeback and reclaim. Compare the existing
[copy-all](copy_all.cpp) and [overlap](overlap.cpp) policies before
registering a new one in [the method registry](registry.cpp).

The members the patches add to the engine's prefix cache and host tier are
defined here too, in [engine/](engine): `prefix_bc.cpp` and `tier_bc.cpp`
hold the definitions, `prefix_members.inc`, `prefix_entry.inc` and
`tier_members.inc` the declarations. `core/mem/prefix.h` and
`core/mem/kvtier.h` include each `.inc` as the last line of its class or
struct, so these are ordinary members with the classes' private access.
The cursors the cache method walks are in the two `.cpp` files with the
policies that construct them.
Patches `rad0082` and `rad0083` keep only the edits inside upstream's own
functions and declarations, and the two are composed together.

The scheduler declares its next-step queries in `core/sched/scheduler.h`.
[engine/scheduler_bc.cpp](engine/scheduler_bc.cpp) implements them in
`rad_core`, using the same lock and request state as the scheduler.
The build tracks this file in `engine.toml`.

The scheduler and memory tests include 20 cache cases from [tests/](tests).
Those files use the fixtures of the including translation unit. Register new
includes in `engine.toml` so a test change invalidates the cached build.
The optional `tier-offload` experiment adds its histogram case separately.

Use the [feature report](../../../../docs/guides/RADIANCE_EXTENSIONS.md#trace-a-feature-from-implementation-to-run)
to distinguish cache encoding, host capacity and prefix reuse. Test
eviction, cancellation and correct resume with fixed model and placement.
Use the [existing recorder](../recorder/README.md) for host tier counters.

## Conversation policy under test

The CPU test `bc_kv_conversation_order_test` calls `make_conversation()` directly.
Serving still offers the registered methods only. The new method uses the overlap
window. It assumes the tier supplies a safe ranked victim before it admits a
departure into full RAM.

Keep one [ConversationOrder](conversation_order.h) per tier under the scheduler
lock. Record each row's last use together with the cumulative count of admissions
at that instant. Use the same clock order for both. Only a hit beyond the shared
stem marks a return. An absorbed or released row leaves the index. On a change
in ownership, pending copies or checkpoint availability, recompute the safe cut
for each affected row without advancing last use. Keep ineligible rows indexed
with an absent cut so the newest return stays protected even while busy.

A cut of zero retires the row. Release only its private suffix. Other rows still
own their shared blocks and checkpoints. With no cut available, defer window
refill or limit the incoming history to a usable prefix. Revalidate the suffix
before applying the cut. Repeat the decision after each cut since ownership
may have changed.

The two candidate sets sort by last use. Returns older than one RAM turnover
form a prefix of their set, so comparing its first eligible row with the oldest
one-off accounts for expiry without reclassifying the tier. This assumes a
constant capacity and monotone admission count over the index lifetime.

`origins.toml` lists the upstream functions that the kv-cache patches replace or edit. `bigcherry pin-triage`
reports each one whose upstream text changed at a bump, and any other upstream function that starts writing the
eviction list or the index (RUM74 step 4).

## Sizing the overlap window

Use `bc_kv_cache_carousel production 16 65536 1.5 carousel 0 1 pace` to
compare the policies with the same requests and copy budget. In this scaled
host simulation the working set exceeded the combined cache by 50%.

| Window | Reused tokens | Reclaim waits |
| --- | ---: | ---: |
| Omitted, auto, reserve or 10% kv | 181,248 | 2 |
| responsive | 121,600 | 0 |
| 3x reserve | 50,608 | 0 |
| 2048mib | 48 | 0 |
| all or copy-all | 0 | 0 |

The extra copies in `responsive` let the scheduler reclaim entries immediately
in this trace. They also displaced older prefixes. A numeric target that fills
the host tier still uses overlap eviction. Only `all` selects copy-all.
These counts depend on the request order and capacity.

On a three-rank Qwen 27B start with `responsive` and a 931,504-token pool,
the start log and `/sessions` both reported 29,108 entries (23,368,368,128
bytes). Two 15,329-token requests returned the expected word. Neither
request forced a reclaim wait, so this checks reporting only.

### When overlap fills RAM

Keep prefixes that a request has used again ahead of one-off prefixes for
one host capacity of VRAM departures. Within each group the most recent use
wins. Remove the deepest eligible end first on an exact tie so that shared
starts remain available. A restored parent can be older than its children,
so admitting that parent always costs an eligible end when RAM is full.

The host carousel's `recent` case replays the order of 40 conversations
and 18 returns. With 32,768 device entries and 49,152 host entries, all
three returns to files 24, 23 and 22 reused their full prefixes. Files
14, 13 and 12 had already left the cache. A strict rotation larger than
the available space can lose every hit when each next request arrives
just after its conversation was evicted.
