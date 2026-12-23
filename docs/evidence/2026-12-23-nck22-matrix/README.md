# NemoChonk placement comparison

These are individual screens on build `6ad72360c2dbe9b2f65e3cd33d258ce4`. Repeat finalists before changing the default. All serving arms request 1,048,576 shared BF16 tokens and eight sessions, with no explicit session length. Use stock power, adaptive MTP up to three, block verification, coupling on, prefill interleave auto:1, no host KV and a 2048-token prefill batch. Hardware page rounding can give a few extra cache tokens. A session is still limited to the model maximum.

## S, shipped TP3 ownership

The two XTX ranks each own 164 experts per layer and the R9700 owns 184. The native plan reported 1,048,640 cache tokens and 1,048,576 per session. All three ranks reported zero promotions, demotions and staged experts over 1,531 dispatches each. Free memory at startup was 5.84, 5.84 and 2.30 GiB, respectively. KV used 180.62 MiB on each XTX and 10.23 GiB on the R9700. See [the native BF16 comparison of these weights](../2026-12-23-nck22-heat/README.md).

Use `nck18_mtp.run(port, 128, (1, 4, 8))`. Each row gives aggregate wall throughput over six benchmark tasks. Decode step time excludes mixed steps. Cold completion requests use 32,768 and 131,072 input tokens with a one-token reply. Token zero is 629 and each subsequent token is `1000 + (317 * j + length) % 30000`, starting at j = 0. Both reported zero cached tokens and took 11.826 and 49.187 seconds respectively.

| Temperature | Clients | Tokens/s | Decode ms/step | Tokens/step | Accepted |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 187.97 | 11.234 | 2.389 | 46.71% |
| 0 | 4 | 377.32 | 16.493 | 7.856 | 57.76% |
| 0 | 8 | 495.35 | 20.860 | 13.792 | 67.45% |
| 1 | 1 | 210.57 | 11.160 | 2.674 | 59.88% |
| 1 | 4 | 397.58 | 17.135 | 8.659 | 62.97% |
| 1 | 8 | 484.08 | 21.170 | 13.982 | 70.45% |

## Helper admission

The compiled MXFP4 graph selected device rows for widths 1, 4, 16 and 2048 with each architecture's helper libraries. The original card format lists refused an R9700 helper before startup. The trials use the updated archs.yaml in an isolated serving work root. No installed files changed.

The first TP2 sizing run put 6,746 experts on the R9700. The worker served 5,523 routes during startup. Both XTX cards reserved 10.37 GiB of KV apiece. The engine reported 3.59 GiB of host experts per rank and 1,153 and 1,149 promotions. This start establishes the memory cost only. Exclude it from speed comparisons.

At a 29,200 MiB budget, the sealed R9700 assignment matched all 9,160 requested experts. A separate trace recorded only top-10 IDs and batch geometry from benchmark prompts at 1, 4 and 8 clients. Fit each layer with equal offload counts per XTX half, exchanging pairs within each half to reduce the estimated slowest rank's work. Weight batches up to 4, 16 and 32 rows at 30% each and larger batches at 10%. The R9700 received 39.5% of weighted selections on training conversations and 42.3% on the held-out conversations. The live worker served 8,176 routes during startup.

Each XTX had 2,588 trunk experts and 256 draft experts left. The 2,844-slot slab included 32 shadow slots, leaving 32 experts backed by host RAM. Each rank promoted 32 experts (102 MiB) despite 1.08 GiB free. Exclude this start too. Continue the layout comparison at 262,144 shared tokens and size the winning layout separately.

## Fixed comparison pool

The common test pool is now 262,144 tokens over eight sessions. Use the [262K control](s262.json) for every comparison below. The engine reported 262,208 physical tokens and a session limit of 262,144. The activation arena was about 1.14 GiB. The XTX cards each used 180.62 MiB for KV and had 5.84 GiB free. The R9700 used 2.61 GiB for KV and had 9.93 GiB free. Each rank had zero promotions, demotions and staging over 1,562 dispatches. Both prefill requests were cold.

| Layout | T0 tok/s 1 / 4 / 8 | T1 tok/s 1 / 4 / 8 | 32K seconds | 128K seconds |
|---|---|---|---:|---:|
| S | 187.02 / 377.55 / 480.96 | 197.59 / 365.07 / 476.88 | 12.212 | 49.581 |

## Spare-slot correction and matched comparison

The lower comparison pool did not remove the underlying problem. The runtime sized the full expert plane by payload alone. The mover reserved 32 slots out of that plane even with over a GiB unused. On symmetric Nano worlds the correction uses only spare room after KV and weight pools, and only if it covers every rank's rounded static bytes plus full expert floor. The composed-block tests include an exact fit and a one-byte shortage on the last rank.

The following rows use build plan `3403324d68d65af08967747185a86a52` on the 2.12.1 qualification branch. Compare against the new S on the same build. The 262,144-token pool, eight sessions and adaptive drafting remain unchanged. Both layouts logged zero promotions, demotions and staging on all ranks.

| Layout | T0 tok/s 1 / 4 / 8 | T1 tok/s 1 / 4 / 8 | 32K seconds | 128K seconds |
|---|---|---|---:|---:|
| [S](control-spares.json) | 187.70 / 370.95 / 489.25 | 195.57 / 379.74 / 465.42 | 12.190 | 49.555 |
| [1](arm1.json) | 123.54 / 291.97 / 438.97 | 125.77 / 317.56 / 447.27 | 11.342 | 65.046 |
| [2](arm2.json) | 111.89 / 261.18 / 383.07 | 119.33 / 276.06 / 372.95 | 11.984 | 67.996 |

Arm 1 assigned 4,818 trunk experts to the R9700. The sealed map matched the calibrated set. Each XTX held 4,759 trunk and 256 draft experts in 5,047 slots including 32 spares. The allocator raised each weight budget from 18,288 to 18,396 MiB. Each rank reported 2.25 GiB static, 2.75 GiB KV, 1.15 GiB activation arena and 1.84 GiB free. The R9700 held 15 GiB of experts and served 40,570 requests with 18,619,705 routes. The helper received 39.35% of weighted training selections and 37.62% on held-out conversations. All 1,449 dispatches per XTX were free of expert movement.

The solo greedy step grew from 11.23 to 18.49 ms even though acceptance increased from 46.6% to 49.1%. The 32K gain does not justify a deployment change given slower decode and 128K prefill. These screens do not isolate the cause of the extra step time.

Arm 2 kept the same R9700 assignment and put the 321 coldest remaining trunk experts from each half on the 6900 XT. Each XTX had 4,438 trunk experts, 256 draft experts and 32 spare slots. Its weight budget grew from 17,265 to 17,373 MiB with 2.25 GiB static, 2.75 GiB KV, 1.15 GiB activation arena and 2.84 GiB free. Neither rank moved experts in 1,448 dispatches. The R9700 served 18,722,824 routes and the 6900 XT served 2,065,382 from its 642 experts (about 2 GiB). Greedy solo decode took 20.23 ms/step with 48.5% acceptance. Adding this helper slowed every decode cell and both cold prompts compared with arm 1.

## Matched quality

The native BF16 trunk supplies the reference for both the quantized TP1 control and each candidate. With MTP off, compare the same 4,202 positions across 16 documents. Resample whole documents in pairs 50,000 times. The intervals below are candidate minus TP1. Top-1 measures agreement with BF16's highest probability token.

| Map | Mean KL | p99.9 KL | Top-1 | Mean KL difference, 95% CI | Top-1 difference, 95% CI (percentage points) | TP1 only / map only |
|---|---:|---:|---:|---|---|---:|
| [1](arm1-paired.json) | .006174 | .09501 | 96.64% | −.000562 to +.000796 | −.733 to +.449 | 77 / 68 |
| [2](arm2-paired.json) | .006268 | .10519 | 96.57% | −.000427 to +.000862 | −.850 to +.387 | 89 / 77 |

Both pass NCK07. The intervals allow a small loss. Disabling drafting and removing the vision setting for recording changed the engine reservation from 5,507 to 4,703. Discard the initial arm 1 recording with different helper IDs. In the scored repeats, adjust the ranking prefix to the measured reservation and compare the complete sorted layer and expert pairs for each helper with the timing manifest. All 4,818 pairs matched on the R9700 and all 642 on the optional 6900 XT.

### Reproduce ownership

The [arm 1](arm1-map.json) and [arm 2](arm2-map.json) maps are the sealed helper sets on build `3403324d68d65af08967747185a86a52`. Entries are ordered by helper (R9700, then 6900 XT if present). Each layer has a hexadecimal mask with bit 0 at the right. Bit *i* selects expert *i*. The engine retains every other expert, with the lower and upper halves on the two XTX cards respectively. All draft experts stay on the engine.

### XTX helper check

[Arm 3](arm3.json) used a single R9700 with two XTX helpers on private build `e817a730dec1b2f2e8026db9046b07ff`. This build also limits the TP1 engine reservation to leave room for mover spares. The first sizing run without that extra correction timed out loading weights. Its slab had 7,316 slots including 32 shadows for 7,316 experts. Exclude it from timing.

With the correction the [two XTX helpers](arm3-map.json) held 3,783 experts each (about 11.78 GiB apiece) and served 14,731,989 and 12,909,013 routes. The R9700 held 6,770 trunk and 512 draft experts in 7,314 slots including 32 shadows. Its weight pool grew from 27,625 to 27,734 MiB with 4.31 GiB static, 2.96 GiB KV and 360 MiB free. The mover reported zero promotions, demotions and staged transfers in 1,482 dispatches. The cold prompts took 11.080 and 45.336 seconds. Aggregate throughput at 1/4/8 clients was 79.08 / 233.79 / 371.63 tokens/s at T0 and 88.42 / 235.08 / 379.04 at T1. This proves native helper execution. Keep the TP3 default for decode.

### Single engine and three helpers

The TP1 helper planner formerly divided the available expert plane by the expert size. That assigned all 7,316 slots to payload with 32 shadows still needed. Build `e817a730dec1b2f2e8026db9046b07ff` instead accounts for rounding, shadows, staging and alignment using the measured full expert floor. It reserved 7,282 units on the R9700 in both trials above and below. No KV allocation was reduced.

[Arm 4](arm4.json) kept the same 6,770 trunk and 512 draft experts by count on the R9700. Its [map](arm4-map.json) assigns 3,462 units to each XTX and the coldest 642 to the 6900 XT, in that order. The engine again held 7,314 slots including 32 shadows. The measured weight pool, KV and free VRAM matched arm 3. No experts moved in 1,437 dispatches. The helpers served 12,789,983 / 13,007,615 / 1,619,566 routes.

| Layout | T0 tokens/s 1 / 4 / 8 | T1 tokens/s 1 / 4 / 8 | 32K seconds | 128K seconds |
|---|---|---|---:|---:|
| 3 | 79.08 / 233.79 / 371.63 | 88.42 / 235.08 / 379.04 | 11.080 | 45.336 |
| 4 | 79.42 / 233.24 / 362.53 | 87.08 / 225.60 / 359.66 | 10.707 | 44.011 |

The paired gate used the same 16 documents as arms 1 and 2. Recording without drafting and the vision placement setting reduced the reservation to 6,494 for arm 3 and 6,452 for arm 4. Exclude recordings with mismatched ownership. Adjust the ranking prefix and require the same complete expert sets as the timed runs. The no-transfer measurements above apply to the serving runs.

| Map | Mean KL | p99.9 KL | BF16 top-1 | Paired KL 95% CI | Paired top-1 95% CI (percentage points) |
|---|---:|---:|---:|---|---|
| [3](arm3-paired.json) | .006196 | .10281 | 96.64% | −.000346 to +.000572 | −.793 to +.415 |
| [4](arm4-paired.json) | .006273 | .12647 | 96.67% | −.000297 to +.000669 | −.757 to +.459 |

Both intervals include zero for both layouts. Both cold prompts improved compared with S, but neither configuration meets the decode requirement. Keep S as the default.

### Combined TP3 settings

[S with the requested options](all-on.json) ran on build `3403324d68d65af08967747185a86a52` with heat order H, 3,903 MiB of automatic host KV, nearest prefix resume, an interval of 4,096 and adaptive block verification up to depth three. The engine reported 393,360 tokens in host KV and zero expert movement in 1,535 dispatches on each card. This measures tier activation. It does not prove a displaced conversation resumes. The engine accepted `pipelined-prefill: on` but the plugin ignored the setting. Treat this as a serial prefill trial. Helper combination has no role here.

| Condition | T0 tokens/s 1 / 4 / 8 | T1 tokens/s 1 / 4 / 8 | 32K seconds | 128K seconds |
|---|---|---|---:|---:|
| S | 187.70 / 370.95 / 489.25 | 195.57 / 379.74 / 465.42 | 12.190 | 49.555 |
| Combined | 182.76 / 377.75 / 490.30 | 204.37 / 361.33 / 478.43 | 11.993 | 49.033 |

The H container had the original experiment's SHA-256 `d9d11f2f958ed919d6311734924d16b44b507d8d0f0099ea007b845ad38cf760`. The [paired quality run](all-on-paired.json) used H for the TP1 control too. Mean KL was .006484 and top-1 was 96.60%. Both paired intervals include zero. Keep S pending isolation of the slower greedy solo and sampled four-stream cells. The cold gains cannot be attributed to the pipeline.
