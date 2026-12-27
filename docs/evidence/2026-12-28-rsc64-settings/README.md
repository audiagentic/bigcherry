# RSC64: which layout values can go, and which numbers are typed by hand

## How the values were compared

Build of main `271a2af2c`. For each of the 34 layouts and each key, `bc-serve explain --json` was run on a copy without
the key and its effective values were compared with the original's. No card was used. Three helper test layouts
(`qwen4-r9700-iq4r-2xtx-helpers`, `qwen4-r9700-iq8r-2xtx-helpers`, `qwen4-tp2-xtx-iq4r-r9700-helper`) are refused as
they stand for lack of `handoff.heat`, so they are not in the counts.

`explain` shows only what `bc-serve` projects. A key it does not show counts as unknown, never as removable:
`draft-window`, `draft-verify`, `draft-hybrid` (8 layouts), `draft-coupling`, `draft-short-from`,
`checkpoint-draft-window`, `prefix-cache-early-publish`, `vision-tower-placement`, `power.profile`, and some
`kv-cache-tokens`, `prefill-interleave` and `reasoning-effort-map` values.

## Step 2: values that equal the default

| Key and value | Layouts | Same effective value without it | Recommendation |
|---|---:|---|---|
| `kv-cache-dtype: bf16` | 7 | yes | keep: it says which cache the layout was measured with |
| `max-num-batched-tokens: 2048` | 11 | yes (the engine's default is also 2,048) | keep or drop, no effect either way |
| `max-model-len: 262144` | 4 | in `explain` only; the engine derives the length from the model and the cache | keep: not equivalent |

Every other value that `explain` shows changes when it is left out, or a managed start refuses the layout
(`num-speculative-tokens`, `rope-scaling`, `tp-wire`, `server.kernels`, `server.host`, `handoff.heat`,
`handoff.heat-form`). `histogram-period-s: 1` is the exception that `explain` does not show: read from the source,
`bc-serve` sets 1 itself for a layout with helpers.

**No layout was changed.** Dropping a value changes the layout's hash, so its next start measures the memory plan again,
and the values that could go (the 18 above and the 13 `histogram-period-s: 1`) buy nothing. They may go when a layout is
edited anyway.

## Step 3: numbers typed by hand

| Key | In use | Without it | Rule that could replace it |
|---|---|---|---|
| `checkpoint-interval` | 4,096 in 16 layouts | 2,048 | a choice, not the default: keep until snapshots are timed at both |
| `max-num-seqs` | 8, 4, 2, 1 | 256 | a choice about sessions: keep |
| `kv-cache-tokens` | 524,288 and 1,048,576 | the largest that fits | experts-first (NCK27) covers the case of experts before cache; keep only where less cache is wanted |
| `host-pool-mib` | 0, 2,048, 8,192, 49,888 | the schema shows 9,216 and the measured plan overrides it | NCK27 part B covers `nemochonk-tp3-xtx` |
| `host-kv-mib: 0` | 10 layouts | the larger of 12,288 MiB and `auto` | a choice: no RAM cache |
| `expert-split` | 128,128; 204,204,104; 214,214,84 | even split | derive from each card's free memory and speed; only the equal split could go, and `explain` cannot show the two are the same |
| `tp-ownership` | 9 layouts | even split | shares by measured card time (NCK16); list entry only |
| `tune-pin` | 7 layouts | the tuner chooses | measure what the tuner picks before removing a pin |
| `max-num-batched-tokens` | 4,096 once | 2,048 | a measured choice for that layout |
| `pipelined-prefill-min-rows` | 256 in 4 layouts | the plugin's own | from the measured crossing of the two paths |
| `histogram-period-s` | 1 in 13 layouts | 1 (`bc-serve` sets it; `explain` shows 60 for lack of a run folder) | it repeats the default already |

Not done here: each stated `kv-cache-tokens` was not compared with what experts-first would give. That needs the memory
plan of a start, so it stays with the next start of each layout. The layouts README keeps its tables on context length,
the RAM cache, time limits and power, which explain rules; `SETTINGS.md` is the list of keys.

## Step 4: for the owner

No production value is worth dropping.
