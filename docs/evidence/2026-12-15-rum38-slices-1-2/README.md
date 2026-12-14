# RUM38 slices 1 and 2: the IQR-V4 helper contract and admission, card-free check

No card was used (`HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1`). Paths use `<work-root>`, `<dev-root>`, `<models-root>`.
Subject: container `<models-root>/qwen4-35B-A3B/rad/qwen4-35b-a3b-iq4r-v4-df2.rad` (40 layers x 256 routed experts, hidden 2048,
intermediate 512) and the release `bc-radiance-2090.19.3` (carries #2347 contract, #2807 reader).

## What was already merged

Slice 1 (the contract: `MOE_FMT_IQR`, `parse_formats`, plane-derived sizes, `archs.yaml` formats, `moe_backend_test` with
1,118,280 / 598,040 bytes) is #2347. Slice 2's reader change (gate+up and down carry their own trellis run) is #2807. This
note records the remaining slice 2 checks against the real container and the released `bc-serve`.

## 1. The real container through the helper backends

A scratch program opened the container with `bc::experts::Container` and called `backend_accepts` / `laid_out_bytes` (the
code the worker and the owner planner use), over every routed expert:

| helper card | formats it lists | result |
|---|---|---|
| gfx1201 | w4nl64, iq8r, iq2_xxs, iqr | accepted (10,240 of 10,240) |
| gfx1100 | w4nl64, iq2_xxs, iqr | accepted (10,240 of 10,240) |
| gfx1030 | w4nl64, iq8r | refused at expert (0,0) (no `iqr`: slice 5) |

Before #2807 the same call accepted 0 of 10,240 on every card (the earlier probe in RUM38).

Sizes: first expert 1,716,320 bytes (1,118,280 + 598,040), total 17,575,116,800 bytes over 10,240 experts = **16.37 GiB**.
RUM38's "16.76 GiB" was a rounding slip (1.716 MB x 10,240 is 17.575 GB); the per-expert sizes were right.

## 2. `bc-serve explain` of the two helper layouts (offline)

Scratch configs (not shipped; a shipped config needs a Qwen4 heat seed in the bundle, which does not exist) derived from
`qwen4-r9700-iq4r` and `qwen4-tp2-xtx-iq4r`, with one `helpers:` entry each and a heat file placeholder:

| layout | engine | helpers | helper formats | derived helper budget | experts need |
|---|---|---|---|---|---|
| R9700 engine + XTX helpers | gfx1201 x1 | gfx1100 x2, head, plugin libr3d-bc | w4nl64, iq2_xxs, iqr | 23,235 MiB each (46,470 total) | 17,575 MiB |
| XTX pair (tp2) + R9700 helper | gfx1100 x2 | gfx1201 x1, head, plugin libr4d | w4nl64, iq8r, iq2_xxs, iqr | 29,978 MiB | 17,575 MiB |

Both print `native admission preflight: PASS`. The kernel list must carry the topology plugin (`libr3moe`, and `libr4d` for a
gfx1201 helper): without it `bc-serve` refuses the config before any expert check, which is the message a config author sees first.

## Not covered

Slice 2's `worker_footprint_test` has no IQR case: the footprint depends on the model shape and the lanes, not the weight
format (one `fixed_bytes` for every format), so there is nothing format-specific to assert. The budgets above come from the
same footprint code. No card run, no decode, no helper start; slices 3 and 4 are still open, and no config is shipped.
