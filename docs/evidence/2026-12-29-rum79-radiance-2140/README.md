# Radiance 2.14.0 against 2.13.0: what changed, and what of ours it replaces

Read on 29 December 2026 for [RUM79](../../planning/completed/patching-radiance-upstream/RUM79.md). Source reading and card-free
trials only: **nothing here was measured on a card, and 2.14.0 was not built.** Effects on our layouts are expectations to test.

2.14.0 is `9de96b5faed138c869a36611e8f269d229454c4c`: one commit on 2.13.0, 1,009 files, +84,720/−22,899 lines, ABI 54. The bump to
2.13.0 was 232 files.

## What it replaces of ours

| Ours | Upstream 2.14.0 | Result |
|---|---|---|
| `rad0114_chain_beyond_upstream` | The same rule, in the same two places of `core/device/aql.cpp`: the barrier behind a peer collective only on a shared card | **Drop the patch** |
| `rad0102_native_device_weight_tables`, edit `claim-log-include` (not in production) | The include is there | Drop the edit |
| `libr2d-exp`: `moe_gemm_mxfp4a8_bc`, `relu2_clamped_quant_fp8_g32_bc` (KSR11, experimental, held as slower) | `r2d_moe_gemm_q_mxfp4` and `r2d_relu2_clamped_quant_fp8_g32` for gfx103x | Upstream's become the default. Compare in one kernel replay when the 6900 XT work resumes; ours then goes if it is not faster |
| `rad0142_draft_window_default`, `rad0073_growth_error_status`, `rad0079_tier_rebind_lost`, `rad0132_tier_empty_leader`, `rad0136_prefill_loan_return` | No equal | Keep |
| RUM57 expert ranking and ENG25 rank balance | `core`/`arch` "expert order" (`rad_expert_order.h`): see below | Does not replace them |

## What matters to our layouts

| Area | Change | Expected effect; what to check |
|---|---|---|
| Admission | A request with a cached prefix waits for running requests to free cache room. Before, its cached prefix was cut | Fewer lost prefixes with several long sessions, possibly a longer wait for the first token. Check with our pressure run |
| Prefix cache | The expiry and eviction loops were rewritten (`sweep_root` is gone, tier entries are dropped in batches) | The largest port: rad0081, 0082, 0083 and three units of `kv-cache` |
| Launch layer | Lanes are spread over the command processors, spare queues are reused, runtime host mappings are locked against memory compaction | Aimed at whole-machine GPU stalls, which we have seen. Our rad0137 and rad0138 apply unchanged |
| Chained launches | Many kernels gain or change a chain wait; exchanges chain only up to 64 rows | Compare launch by launch (rule of RUM60) |
| Exchange | Scratch memory of a parked model is freed; coded slot sizes and alignment changed | Our `libexchange` copy must offer the same three park functions, or RSC38 swaps free less memory. The GLM16 grid figures do not carry over |
| R9700 | INT8 prefill tile for 256-wide groups, later activation loads, `r4d_gemm_iqr` grid | 27B and IQ8R prefill may gain. We own copies of both files, so take upstream's version and reapply our part |
| RX 7900 XTX | Constants moved out of the loop in the IQR expert decode (Flash-Next helpers); `r3d_gemm_inta8_wmma` uses separate multiply and add | The second one changes results slightly: needs a KL check on each layout that selects it |
| NemoChonk | Uneven vocabulary shards, both drafters, vision tower on one rank | rad0125 and rad0126 port after rad0016 and rad0018. The new group-256 kernel does not fit our group-128 split |
| Glimmer | INT8 attention rows for steps of up to 16 rows on the R9700, a fused quantising gate, feed-forward split by units | Port rad0121. Check that the new rows do not take over from our 16/8 cache rows |
| Qwen4 | The page size of its sparse attention is checked, GGUF input, more configuration checks | No change expected |
| Compiler | ROCm 10.1 pairs fewer instructions unless its compiler is patched: 1.4–3.5 % slower on some FP8 prefill tiles, by upstream's figures. Upstream's image has the patched one | Bump on ROCm 7.2.4 first, then compare 10.1 with the patched compiler (RUM79 part C) |

## New options

| Option | Use for us |
|---|---|
| `--reply-snapshot` | None now: one card only, sliding-window models |
| `--prefill-staging on\|off` | States what was decided silently before. Compare with rad0136 in the Flash-Next long prompt check |
| `--spec-ngram-cost` | A fixed value makes drafting repeat exactly between runs. Useful for paired measurements |
| `--grammar-mask-mib` | None now |
| `--vision-tower-placement disk` | For ENG24, not for a tower split over cards |
| Host experts in MXFP4 and trellis formats on the CPU | None: not with whole experts per rank |

**Expert order.** Upstream pairs hot and cold experts and gives each pair to the least loaded card. It applies only to NemoChonk when a
layer stores its experts at more than one rate and each card owns whole experts. Our containers use one rate, so it stays off. Two
ideas are worth comparing when ENG25 resumes: pairing hot with cold, and reading the profile once for all ranks.

## New models

Cascade-3 30B-A3B, a 1.5-bit Bonsai, BEN2 and SeedVR2 7B, a Hy4.1-flash recipe, GGUF input for Qwen3.5, Qwen4 and Glimmer. None serves a present
layout. Hy4.1-flash gets its own plan; nothing is planned for the others.

## Trial of our patches

Main `14645305e`, private clone. With #4045 three more edits of rad0082 fail (`core/mem/prefix_file.cpp`); the counts per patch stay.

| Source | Patches | Fit | Fail | Blocked by one that fails | Quarantined | In upstream |
|---|---:|---:|---:|---:|---:|---:|
| Production | 55 | 22 | 15 | 15 | 2 | 1 |
| Whole catalogue | 74 | 32 | 18 | 20 | 3 | 1 |

Failing edits in the whole catalogue: 48, or 51 with #4045.

| Cause | Edits | Patches |
|---|---:|---|
| They edit upstream's own test files | 13 | 0027, 0028, 0048, 0056, 0077, 0081, 0082, 0132, 0147 |
| Prefix cache and host tier | 17 (20) | 0081, 0082, 0083, 0143 |
| Our field stands at the end of a structure that upstream extended | 3 | 0018, 0020, 0048 |
| A function gained a parameter | 4 | 0016 |
| Other changed code | 11 | 0002, 0027, 0044, 0055, 0056, 0098, 0121, 0142 |

- Native rewrites: every anchor still matches; those on files that a failing patch creates are unchecked.
- Owned copies: three `kv-cache` units and two of `libr4d-bc` need upstream's change; one is unchanged.
- Syntax gate with ROCm 7.2.4 on the 22 patches that fit: gfx1201 passes. gfx1100 cannot be judged until the port, since the
  components need files from patches that fail. There is no gfx1030 gate.
- [Speed scan](speed-scan.txt): one new waves-per-EU limit (`moe_mxfp4_run_kernel`), no new load hints (moved lines only), 46 new kernel names of
  which most moved to another file.
- Rows that shadow ours: none by name. The check against a built library is still to do.

## Step 4

[Cache port, request replay, restart and host cost](cache-port.md)

[Step 6 · Admission and layout checks](card-free.md)
