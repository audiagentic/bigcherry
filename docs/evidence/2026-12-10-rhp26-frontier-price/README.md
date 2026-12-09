# RHP26 step 2: the frontier priced, each tier against its own planner answer (card-free table, one short plan measure)

Tool: `layer_tier_table.py` with `--tier-manifest NAME=M.json` (a tier's own planner answer) and `--idle-us` (default 45, the RHP25
idle-layer cost per layer per pass). Same container directories and heat snapshot as step 1.

Planner answers (`qwen4-tp2-xtx`, two 7900 XTX, `kv-cache-dtype i8`, 4 sessions of 65,536 tokens, `expert_tiered`):

| tier | experts plane | KV plane | KV B/token | context |
|---|---|---|---|---|
| iq4r (step 1's manifest) | 7.62 GiB | 1.68 GiB | 11,600 | 155,749 |
| iq8r (measured now: `bc-serve start` of the iq8r config on the two cards, 20 min `gpu0,gpu1` lease, stopped after the manifest was written) | 15.23 GiB | 1.68 GiB | 11,600 | 155,749 |

The iq8r plane is twice iq4r's (the planner's own result; I did not trace why).
Step 1 priced iq8r with iq4r's 7.62 GiB, which was wrong for iq8r; its row (10.89 % remote heat) is replaced below.

## Heat-only placement at each tier's own budget

| tier | layers fully local at the budget | remote heat | layers with remote work |
|---|---|---|---|
| iq8r | 19 / 40 | 1.36 % | 40 / 40 |
| iq4r | 18 / 40 | 1.94 % | 40 / 40 |

iq8r keeps more of the routed mass local than iq4r (5,119 against 4,743 experts, 15.23 against 7.62 GiB), so it has the lower remote heat.

## Frontier priced (45 us per layer per pass)

Fully local layers p (hottest layers first), the rest of the budget heat-only. Saved time is layers with remote work removed
times 45 us a pass. Extra remote heat is against p = 0.

| p | iq8r extra remote heat | iq8r saved us/pass | iq4r extra remote heat | iq4r saved us/pass |
|---|---|---|---|---|
| 2 | +0.29 pt | 90 | +0.43 pt | 90 |
| 4 | +0.71 | 180 | +1.04 | 180 |
| 8 | +2.20 | 360 | +3.15 | 360 |
| 12 | +5.16 | 540 | +7.35 | 540 |
| 16 | +11.17 | 720 | +18.00 | 720 |
| 18 | +19.10 | 810 | +37.18 | 810 |
| 19 (all that fit) | +27.45 | 855 | | |

Per layer moved, saving is a flat 45 us a pass while the extra remote heat grows: iq8r about 0.18 point a layer for the first
four, 0.74 point a layer from 8 to 12, 4 points a layer from 16 to 18. At iq4r the same spans are 0.26, 1.05 and 9.6 points a layer. The
cheap region is p up to about 8 at either tier (0.3 ms a pass for 2-3 points of remote heat); beyond 12 the remote heat
roughly doubles every two layers. Whether any of it pays depends on the time a remote-routed token costs against the 45 us,
which the planner reads from the helper latency; this table gives that planner the two curves.

## Context

At a fixed experts plane, making layers whole moves the same bytes, so context does not change. The context-equivalent column
of the tool (bytes of the whole layers divided by KV bytes per token; iq8r 70,508 tokens per layer, iq4r 38,056) is an
upper bound for a plane trade, not a gain: the planes are sized together (the KV plane stayed 1.68 GiB when the experts plane
doubled), so the trade is not one for one. The KV plane is at the per-session floor the config asks for (4 sessions), not the
limit of what the cards hold.

## Caveats

The heat is one recorded run. Layer bytes and heat mass are uniform in this model, so the frontier is decided by within-layer
skew only. The iq8r planner answer came from one measure on two cards with production down; no decode was run.
