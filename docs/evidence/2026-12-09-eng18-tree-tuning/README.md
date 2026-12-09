# ENG18 tree tuning: per-rank profile (2026-12-09)

**Stage map:** This file covers per-rank profiling. Continue with [row provenance and benchmark audit](KERNEL_TUNING.md), [settings-first A/B screen](TUNING_AB.md), and [matched one/eight-stream and long-prompt remeasurement](STAGE4.md). The detailed metric files are linked from those reports. The production profile remains unchanged.

## Stage 1: matched one-stream per-op profile

**Status: measured; no runtime tuning claimed yet.** On the mixed TP3 layout, the two gfx1100 cards bound the expensive **target verification**, not the tree selector. The gfx1201 card spends much more time inside synchronization collectives, consistent with waiting for the gfx1100 ranks. The incremental cost of the 13-node BF16 tree over the 7-token chain is concentrated in **GDN tree verification** and **collectives**; the selector is negligible.

One owned, short GPU lease per arm, sequentially, with `--wait`; all four served and stopped normally. Installed `bc-radiance-2060.8.2` was run read-only, with a native config derived from the production long profile. One identical 37-token prompt, greedy seed 17, 384 generated tokens, single request per arm. `models.qwen27b.profile-ops=true` activates native `--profile-ops`. The only other changes: depth 3 / 7 / 13, and for trees the kernel list additionally loads `libr3d` and KV changes to `bf16` or `i8`. Cards, topology, model, power policy, TP ownership and remaining native config stayed as production. No host-specific paths or machine identities are required to reproduce the experiment.

The per-rank `per-op timing` tables are printed in the **engine session log**, not the `bc-serve` wrapper log. Classification follows `tools/lab/radiance/tp-profile-split.py`, except `dflash_select` and `dflash_tree` are separated from other draft ops as **selector**. The source data and the per-operation totals are in [profile_per_rank.json](profile_per_rank.json). Rows below are **summed op milliseconds divided by measured decode steps**; they are not disjoint wall time. Synchronizations for `--profile-ops` perturb replay, so do not compare these absolute times with stage-1 unprofiled 19.4 / 21.6 / 25.7 ms/step.

| Arm | Decode steps | Profiled wall ms/step | Rank | Target verify ms | Drafter ms | Selector ms | Collectives ms | Op stream idle ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| n3, mixed KV | 126 | 32.595 | 0 gfx1100 | 21.660 | 2.587 | 0.016 | 3.824 | 3.492 |
| | | | 1 gfx1100 | 21.561 | 2.549 | 0.015 | 3.963 | 3.492 |
| | | | 2 gfx1201 | 18.807 | 2.303 | 0.012 | 6.802 | 3.855 |
| n7 chain, mixed KV | 96 | 33.557 | 0 | 22.379 | 2.828 | 0.022 | 4.642 | 3.495 |
| | | | 1 | 22.296 | 2.784 | 0.022 | 4.773 | 3.488 |
| | | | 2 | 19.436 | 2.493 | 0.018 | 7.740 | 3.849 |
| n13 tree, BF16 KV | 79 | 35.582 | 0 | 23.918 | 2.825 | 0.055 | 6.214 | 3.369 |
| | | | 1 | 23.765 | 2.801 | 0.055 | 6.394 | 3.357 |
| | | | 2 | 20.467 | 2.504 | 0.053 | 9.807 | 3.697 |
| n13 tree, I8 KV | 77 | 36.462 | 0 | 24.009 | 3.024 | 0.057 | 6.282 | 3.443 |
| | | | 1 | 23.874 | 2.982 | 0.056 | 6.453 | 3.425 |
| | | | 2 | 20.547 | 2.651 | 0.054 | 9.946 | 3.800 |

**What actually grows at 13 nodes.** On gfx1100 rank 0, the single `gdn_conv_recurrent_update_had(_tree)` family goes from **1.777 to 3.135 ms/step** (n7 mixed KV to n13 BF16 tree); gfx1201 increases from **1.392 to 2.219**. The target `attn_paged(_tree)` family is **0.899 vs 0.772 ms/step** on rank 0, so the new attention mask is not the first thing to optimize on this short prompt. Collective time on rank 0 grows **4.642 to 6.214 ms/step**, while rank 2 grows **7.740 to 9.807**, indicating more time waiting on the slower gfx1100 work. Drafter work stays approximately level (**2.828 to 2.825 ms/step**), and `dflash_tree` selector costs just **0.055 ms/step**. Interpretation is directional because chain/mixed KV and tree/BF16 KV differ, and because op-times can overlap.

The `waited ms besides` value is a kernel-issue-stream idle interval, **not** an independently isolated inter-rank wait. The collective time also includes rank rendezvous, not just PCIe transfer. Without a separate phase trace these figures do not give a strict non-overlapping wall-time attribution. Stage 1's unprofiled multi-prompt throughput remains the deployment evidence, not these synchronized diagnostics.

## Row binding and tuning implications

The engine's rank receipts and graph show, with both BF16 and I8 tree KV:

| Rank/card | Tree operator | Selected row and provenance | Tunable |
| --- | --- | --- | --- |
| 0–1, gfx1100 | 48 GDN tree layers | `gdn_conv_recurrent_update_had_tree_k128_v128_bf16`, pinned upstream `libr3d` | **No registered tunables** (`ROW_DEV_NOTUNE`) |
| 0–1, gfx1100 | 16 full-attention tree layers | `attn_tree_decode_h256_gqa6_{bf16kv,i8}_bc`, owned `libr3d-bc/attn_decode_rows.cpp` | `splits={0,8,16,32,64}`; default 0, upstream split law |
| 0–1, gfx1100 | DFlash2 tree selector | `dflash_tree_bf16`, upstream `libgeneric_gfx11` | No registered tunables |
| 2, gfx1201 | 48 GDN tree layers | `gdn_conv_recurrent_update_had_tree_k128_v128_bf16`, upstream `libr4d` | No registered tunables |
| 2, gfx1201 | 16 full-attention tree layers | `attn_tree_decode_h256_gqa6_{bf16kv,i8}`, upstream `libr4d` | `splits={0,8,16,32,64}`; default 0 |
| 2, gfx1201 | DFlash2 tree selector | `dflash_tree_bf16`, upstream `libgeneric` | No registered tunables |

Rank receipts show gfx1100 selects `libr3d` + `libr3d-bc`, while gfx1201 selects `libr4d` for the same graph bands. Source: pinned Radiance v2.6.0 `libr3d/r3d_rows.cpp`, `libr4d/r4d_rows.cpp`, `libgeneric/gen_rows.cpp`; owned `engines/radiance/components/libr3d-bc/{attn_decode_rows.cpp,attn_tunables.h}`. Tree GDN constraints include head K/V 128, width 4, anchor state, `q_len <= 16`. Attention is H256/GQA6/page16, `q_len <= 16`, with BF16 queries and I8 or BF16 KV.

**Next tuning order:** (a) verify that the startup native-plan *measurement* did not actually benchmark the decode GDN tree row or calibrate `splits` at 13–16 verify rows; (b) benchmark GDN tree and attention split laws at actual M=8/13/15/16 on each architecture with `rad-kbench`, before any owned kernel change; (c) only if row-level measurements justify it, tune TP ownership or port an improved gfx1100 GDN tree implementation into managed `libr3d-bc` with the unit harness; (d) independently repeat n3/n7/n13/n15 at 1 and 8 streams with long-context decoding, unchanged prompt/output controls, and both BF16 and production-format availability. **No BF16-I8 tree-attention implementation is justified until the tuned BF16 tree proves a positive production-sized margin.**
