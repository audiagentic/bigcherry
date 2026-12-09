# RHP26 step 1: Qwen4 per-layer expert bytes, heat and the placement frontier (card-free)

Tool: `tools/lab/radiance/heat-placement/layer_tier_table.py` (tests: `tools/tests/lab/test_layer_tier_table.py`).
Inputs: `rad-info -v` of the iq8r and iq4r Qwen4 containers (`<models-root>/qwen4-35B-A3B/rad/`), a live raw heat snapshot of
one Qwen4 run (17.2 M routes, `uint32[128][256]`, 40 layers used), and a native manifest whose planner record (`engine_memory`)
supplies the budget. Nothing is a literal: bytes come from the container directory (offset strides, so alignment padding
counts), the budget and KV bytes per token from the manifest.

Budget (iq4r, two 7900 XTX engine cards): experts plane 7.62 GiB, KV plane 1.68 GiB at 11600 B/token (i8) = 155,749 tokens.
The manifest's `unowned_expert_bytes` (17,575,116,800) matches the iq4r container's expert total (16.45 GiB), which is the
cross-check that the byte accounting agrees with the planner.

| tier | expert bytes | layer bytes | layers fully local at the budget | heat-only placement: remote heat | layers with remote work |
|---|---|---|---|---|---|
| iq8r | 30.47 GiB | 780.0 MiB | 9 / 40 | 10.89 % | 40 / 40 |
| iq4r | 16.45 GiB | 421.0 MiB | 18 / 40 | 1.94 % | 40 / 40 |

Findings:

- Every layer has identical expert bytes and (to the route) identical heat mass (2.50 % each: eight routes a token a layer). The
  layer-level trade is therefore decided only by within-layer skew, not by which layers are big or busy.
- Today's heat-only placement leaves remote work in all 40 layers at either tier, so no mailbox graph node is pruned.
- The frontier of making p whole layers local (hottest layers first) and spending the rest heat-only, at iq4r:

| whole layers local | remote heat | layers with remote work |
|---|---|---|
| 0 | 1.94 % | 40 |
| 4 | 2.98 % | 36 |
| 8 | 5.08 % | 32 |
| 12 | 9.29 % | 28 |
| 16 | 19.94 % | 24 |
| 18 | 39.11 % | 22 |

  Each pruned layer saves its mailbox nodes (about 45 us a pass at idle, RHP25) and costs remote heat: the first layers are
  cheap (about 0.26 points of remote heat each up to 8), then steep. The planner has to price that against the helper
  latency per remote-routed token. This is the table step 2 (cost model) consumes.

Caveats: the budget is the one manifest's (iq4r, 2 cards); the iq8r row above uses it for comparison, not as iq8r's own planner
answer (step 2 corrects this: `docs/evidence/2026-12-10-rhp26-frontier-price`). The heat is one recorded run, not a served mix. KV context shown is the plane the planner resolved, not a trade yet.
