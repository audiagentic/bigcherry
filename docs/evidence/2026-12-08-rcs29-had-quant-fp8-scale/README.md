# libr3d-bc's had_quant_act_fp8_bc wrote scales sqrt(128) too small (RCS29)

## What was seen

Installed bc-radiance 2060.0.10, `flashnext-tp2xtx` (TP2 on two RX 7900 XTX with MoE helpers), ABBA with a fresh start per arm: control without
libr3d-bc, candidate with libr3d-bc listed ahead of libr3. Replies differed in every phase while each arm repeated itself; decode ms/step was level.
Without helpers the two arms were byte-identical. Hiding rows of the candidate on a copy of the release narrowed it to `had_quant_act_fp8_bc`.

## Cause

The row was an own launcher over libr3d's `r3d_had_quant.hip`, which folds 1/sqrt(128) into the scale (libr3d's weight convention). libr4d's
convention, which these weights are stored for, leaves the transform unnormalised and divides the whole 1/128 out of the stored weight scale
(`libr4d/r4d_quant_act_fp8.hip`), so the factor was applied twice.

Unit compare on one XTX, installed plugins, four input kinds x M 1, 7, 64, 513, 2048 at n 2560: E4M3 codes bit-identical in all 20 cases; every f32
scale differed from libr3's by the factor sqrt(128) (max relative difference 0.912). A wrong result, not a rounding difference.

## Fix

The own launcher is deleted. `had_quant_act_fp8_bc` is libr4d's `r4d_rad_had_quant_act_fp8` row, built from the unit `quant_act_fp8_bc` already uses.
The same 20 cases against libr3: 0 codes and 0 scales differ.

## Served check

Same ABBA with the fixed plugin on a copy of 2060.0.10 (the installed root untouched), 2026-12-08:

| Arm | decode ms/step (1 stream) | 35k-token prefill s | replies |
|---|---|---|---|
| A1 control | 26.54 | 18.72 | reference |
| B1 candidate | 26.55 | 18.83 | identical |
| B2 candidate | 26.47 | 18.86 | identical |
| A2 control | 26.54 | 18.74 | identical |

Replies compared: four short prompts, one long-prompt reply, one 768-token decode, eight concurrent streams. The candidate's graph selects no row
from libr3 (37 distinct libr3d-bc rows, the collectives included). The helpers load libr3 through `archs.yaml`, so helper rows are not covered.

## Own-row reach

`tools/tests/release/fixtures/libr3d_bc_own_rows.json` derives, from the served graphs and helper recordings, which shipped configurations each row
with own code can serve; `test_libr3d_bc_own_rows.py` fails when it goes stale. The registry's earlier comment that no shipped graph selected this row
was wrong.
