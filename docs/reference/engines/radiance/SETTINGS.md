# Layout settings

Every key a layout in `layouts/radiance` carries: what it does, what happens without it, when to set it. Other pages
explain the features; this page is the one list of keys and defaults. Where the engine decides at load, the rule is given,
not a number.

"Left out" is what a **managed start** (`bc-serve`, `bc-model`) does. Four keys that the engine alone would default are
needed there, and `bc-serve explain` refuses a layout without them: `num-speculative-tokens`, `rope-scaling`,
`tp-wire` with two or more engine cards and `server.host`.

Under `models.<id>` a layout may also use any other option of the pinned engine (`radiance --help` lists them). Only the
ones our layouts use have a row here; every `x-bigcherry` key has one.

## Model and cards

| Key | Meaning | Values | Left out | Set it when |
|---|---|---|---|---|
| `cards` | The card indices the layout runs on | list of indices | required | always |
| `models.<id>.model` | The container or checkpoint served | path or `owner/name` | required | always |
| `models.<id>.tp` | Tensor-parallel ranks | integer | 1 | more than one engine card |
| `models.<id>.tp-ownership` | Uneven split of heads and rows between ranks | `kv=..;ffn=..[;q=..][;lk=..;lv=..]` | even split | unequal cards |
| `models.<id>.tp-wire` | Cross-rank all-reduce payload | `exact`, `wht6` (lossy) | refused with two or more engine cards | always with `tp` above 1 |
| `models.<id>.p2p` | How collectives reach other cards | `auto`, `on`, `off` | `auto`: asks the driver | the host has no usable peer access |

## Sessions and cache

| Key | Meaning | Values | Left out | Set it when |
|---|---|---|---|---|
| `kv-cache-tokens` | Cache size in tokens over all sequences; more than the cards hold is lowered to what fits | integer, 0 | the largest that fits | the cache must leave room for experts |
| `expert-split-fit` | Move expert pairs to a card with room when the requested ownership overflows | `spill`, `fixed` | `spill` | use `fixed` to preserve ownership even if some experts must run from host memory |
| `kv-cache-priority` | Who gets the card on a routed model with no cache size | `experts-first`, `kv-first` | `experts-first` | the cache matters more than resident experts |
| `kv-cache-dtype` | Cache number format | `bf16`, `bf16_i8`, `i8`, `i6r`, `i4r`, `fp8` | `bf16` | more context in the same memory |
| `max-model-len` | Longest context; above the cache it is lowered to it | integer, 0 | the model's trained or YaRN length, lowered to what one sequence finds in the cache | to cap below that |
| `max-num-seqs` | Most sequences in one step | integer | 256 | to hold fewer sessions and size the plan for them |
| `max-num-batched-tokens` | Most tokens in one step | integer | 2,048 | prefill chunks need another size |
| `kv-cache-method` | What the RAM cache copies and gives up | `copy-all`, `overlap` | `overlap` | recurrent or window state |
| `overlap-size` | Host copies protected at the front of the VRAM eviction queue | [window choices](#overlap-window) | `auto` | only with `kv-cache-method: overlap` |
| `prefix-resume` | Where a prefix hit resumes | `exact`, `nearest` | `exact`: same answer as a cold run | to re-prefill less |
| `prefix-cache-early-publish` | Index a prompt's entries while it still prefills | `true`, `false` | `false` | requests share a long head |
| `checkpoint-interval` | Tokens between linear-state snapshots | integer | 2,048 | to snapshot less often (less host memory and copying) |
| `checkpoint-draft-window` | Keep a block drafter's window in snapshots | `true`, `false` | on for a block drafter with a window of its own on a model with linear state, with speculation, prefix cache and checkpoints on; else `false` (releases up to 2130.6.0: `false`) | to state it for an older release, or to turn it off |
| `rope-scaling` | Static YaRN | `yarn:F[:ORIG]`, `none` | refused | always: `none` unless the context goes past the trained length |
| `reasoning-effort-map` | Rewrites a request's `reasoning_effort` | `FROM=TO,...` | passed as sent | the chat template lacks a level clients send |

### Overlap window

Use `models.<name>.overlap-size` with the default method (`overlap`). The default `auto` follows the scheduler reserve, just like
`reserve`. Reclaim still asks for the entries needed on demand. `responsive` doubles the reserve. In a simulated full cache
with back-to-back prompts this cut waiting calls from 243 to 32 and reduced reused tokens by 13%. With 64 decode ticks
between prompts neither choice waited. These are counts from the carousel, not latency measurements.

Use a positive value such as `'1.5x reserve'`, `'10% kv'` (paged VRAM capacity), `2048mib` or `2048` (integer MiB).
Round up to whole entries, with the reserve as the floor and available RAM slots as the final cap. This setting does
not allocate RAM. A window covering every slot leaves no protected host-only history and logs a warning. To compare
with `copy-all`, select `all`, which runs that method directly.

The start log and `/sessions` report `overlap_entries`, `overlap_bytes`, `reclaim_waits` and cumulative `reclaim_wait_ms`.
A waiting call counts once when the scheduler lands copies to make room, even across multiple batches. Background
copies and save drains are excluded. Copy-all has no overlap window.

## Experts and helpers

| Key | Meaning | Values | Left out | Set it when |
|---|---|---|---|---|
| `models.<id>.placement` | Where weights live | `all_vram`, `layer_offload`, `expert_tiered`, `auto` | `auto` | a routed model larger than the cards |
| `expert-split` | Routed experts per rank | even counts summing to the model's | even split | unequal cards or caches |
| `ngram-placement` | Where the n-gram table lives | `auto`, `vram`, `ram`, `disk` | `auto`: first of VRAM, RAM, disk that holds it | host memory is wanted elsewhere |
| `x-bigcherry.helpers` | Cards that serve experts without being engine ranks | list of `{arch, count, placement}` | none | spare cards |
| `x-bigcherry.helper.run` | Nothing any more: helpers always run inside the engine process. Releases before the change started one helper process a card unless this said `engine` | `engine` | `engine` | only for a layout that a 2140.9 or 2140.10 release must also read |
| `x-bigcherry.helper.*` | `combine`, `combine-min-rows`, `combine-threads`, `power-save`, `count`, `engine-ranks` | see the schema | no combining; `combine-min-rows` 256 | rarely; `combine` for combined helpers |
| `x-bigcherry.handoff.heat` | Expert heat file that seeds placement | `@layouts/heat/NAME` | a layout with helpers is refused | with helpers |
| `x-bigcherry.handoff.heat-form` | Form of that file | `counts`, `hot-first` | a layout with helpers is refused | with `heat` |
| `x-bigcherry.handoff.histogram-period-s` | Seconds between expert histograms | integer | 1 with helpers (`explain` shows 60, having no run folder) | to record less often |
| `x-bigcherry.handoff.prequeue` | Queue helper work ahead | `auto`, `off` | `auto` | a measured reason |
| `x-bigcherry.handoff.live-moves` | Move experts between cards while serving | `on`, `off` | `off` | a measured reason |
| `x-bigcherry.handoff.learned-placement` | Place experts from earlier runs' records | see the schema | `off` | a measured reason |
| `x-bigcherry.handoff.small-lanes` | Sizes, in rows, of the helper's small hand-off lanes | `auto`, or up to four rising numbers | one lane of `small-rows` | `auto` for several clients at once: it adds a lane of `small-rows` x `max-num-seqs` rows, at most 32, where the helper pre-queues; the start log says what it chose |
| `x-bigcherry.handoff.histogram`, `x-bigcherry.handoff.placement`, `x-bigcherry.handoff.small-rows`, `x-bigcherry.handoff.max-rows`, `x-bigcherry.handoff.moe-down-tile`, `x-bigcherry.handoff.skip-owned`, `x-bigcherry.handoff.shm` | Helper hand-off details | see the schema | bc-serve's values | rarely |

## Drafting

When several ranks advance the same sequence, rank zero supplies the sampled tokens and draft proposals.
The engine checks the accepted lengths, positions and anchor tokens after each rank finishes its copy.
A disagreement stops the step loop to prevent further use of inconsistent sequence positions.
This applies to greedy and sampled requests without a new setting. Glimmer, NemoChonk and 27B mix
card architectures. Qwen4 uses two cards of the same type. Flash-Next has one engine rank and uses
other cards as expert helpers. NemoChonk uses three serial draft passes on the mistrallarge5 plugin.

| Key | Meaning | Values | Left out | Set it when |
|---|---|---|---|---|
| `num-speculative-tokens` | Draft window, 0 off | integer | refused (the engine alone takes the drafter's own) | always |
| `draft-window` | Fixed or adaptive depth | `fixed`, `adaptive` | `fixed` | acceptance varies between requests |
| `draft-depth` | Let draft confidence decide where to stop a chain | `fixed`, `adaptive` | `fixed` | `adaptive` enables coupled drafting |
| `draft-depth-load` | Account for the cost of extra verification rows under load | `on`, `off` | `off` | multiple sessions with `draft-depth: adaptive` |
| `draft-verify` | How a coupled chain is verified | `token`, `block`, `traversal` | `token` | more accepted drafts per step |
| `draft-coupling` | Couple the target's draw to the draft | `on`, `off` | `off` | sampled requests; `block` verification switches it on |
| `draft-hybrid` | Use a prompt-lookup match instead of the draft head | `on`, `off` | `on` | `off` keeps the head on repeated text |
| `draft-short-from` | Decoding sequences from which a shorter draft block runs | integer, 0, `auto` | never for a chain, from 2 for a tree | many sessions |

## Prefill

| Key | Meaning | Values | Left out | Set it when |
|---|---|---|---|---|
| `pipelined-prefill` | Two lanes for a wide one-sequence prefill step | `auto`, `on`, `off` | the plugin's rule | measured otherwise |
| `pipelined-prefill-min-rows` | Narrowest such step | integer from 128, 0 | the plugin's own | measured otherwise |
| `prefill-interleave` | Decode steps between prefill chunks | 0 to 64, `auto[:SHARE]` | `auto:0.25` | 0 favours the prompt, more favours decoding users |
| `prefill-governor` | Prefill admission and order | `kind=arrival\|cap\|budget;...` | `arrival` | long prompts should not block short ones |
| `vision-tower-placement` | Where encoder towers live | `vram`, `ram` | `vram` | the KV cache needs the room |

## Exchange, kernels, host memory, server and power

| Key | Meaning | Values | Left out | Set it when |
|---|---|---|---|---|
| `server.kernels` | Kernel libraries in selection order | list of library names | the card types' `engine-plugins` in [archs.yaml](../../../../engines/radiance/archs.yaml), with the exchange libraries (two or more ranks) in front and the mailbox libraries (helpers) and `libref` behind | a different order or an experiment library is wanted; a stated list must name the libraries of the layout's cards. A layout without it needs a release that has this composing (KSR05) |
| `server.host` | Listen address | `127.0.0.1` | refused: the engine would take 0.0.0.0, a managed start only takes loopback | always |
| `server.port` | Listen port | port | 8000 | another port is wanted |
| `x-bigcherry.tuning.tune-pin` | Fixed tuner choices for an operation | `op:key=value,...` | the tuner chooses | a measured choice the tuner misses |
| `x-bigcherry.memory.host-kv-mib` | RAM cache | MiB, `0`, `auto`, `'<n>x kv'`, `'<n>x session'` | the larger of 12,288 MiB and `auto` | `0` to disable |
| `x-bigcherry.memory.host-pool-mib` | Pinned host memory for weights | MiB | the measured plan | to force none or a size |
| `x-bigcherry.memory.host-reserve-mib`, `x-bigcherry.memory.host-system-reserve`, `x-bigcherry.memory.kv-tier-verify`, `x-bigcherry.memory.helper-budgets-mib` | Host room left free, tier checking, helper budgets | see the schema | measured or default | rarely |
| `x-bigcherry.power.profile` | Profile of `power-profiles.yaml` | name | `default` | stock power for a baseline |
| `x-bigcherry.limits.<name>` | Time limit of a session phase | seconds | see the layouts README | a slow host |

### Conversation snapshots on the 27B

The `qwen27b-tp3-long-q8` layout targets 144 snapshots, including the 72 for running sessions.
The additional 72 use about 12.2 GiB of pinned RAM. The planner sizes the RAM cache first and
reduces the extra snapshots if free memory or the pin limit is tight. The
[`checkpoint_target_slots` calibration](../../../../engines/radiance/calibration.yaml)
leaves the saved cache file budget unchanged. When switching models, the engine still picks
the most recent complete prefixes whose blocks and snapshots fit.

### The saved cache file

A managed stop writes the cache to `save_ram`, or to `save_disk` when that keeps more conversations. Before a new file is written the older one
is left in place, so a failed write keeps it. The one exception: when removing the engine's own older file is the only
way to keep more conversations in the space there is, it is removed first, and the log says `removed ... to make room
for a longer save`. If that write then fails, neither the old cache nor the new one is on disk.

## About the layout itself

| Key | Meaning | Left out |
|---|---|---|
| `x-bigcherry.schema` | Schema version, 1 | required |
| `x-bigcherry.description` | One line | required |
| `x-bigcherry.ranks` | Engine cards by architecture and count | required |
| `x-bigcherry.variant-of`, `x-bigcherry.differs` | Which layout this varies and in what | not a variant |
| `x-bigcherry.recommended` | Marks the layout to use first | not marked |
| `x-bigcherry.min-release` | Oldest release that can run it | any |
| `x-bigcherry.calibration` | Bounds for calibration runs | see the schema | bc-serve's values | rarely |
| `x-bigcherry.service`, `x-bigcherry.diagnostics`, `x-bigcherry.kernels` | Service objective, lab switches, kernel overrides: see the schema | defaults |
