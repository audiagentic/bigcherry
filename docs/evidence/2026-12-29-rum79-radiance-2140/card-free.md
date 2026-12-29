# RUM79 · Admission and layout checks before moving the pin

The host checks use Radiance v2.14.0 (`9de96b5faed1`) with the proposed patches.
Production, diagnostic, routing evidence and VTP44 evidence sources composed
with 54, 56, 55 and 56 patches respectively. The anchor check and syntax
checks for gfx1030, gfx1100 and gfx1201 passed. See also the
[cache replay and restart checks](cache-port.md).

## Admission

The scheduler fixture injected a declined RAM restore beside two active
requests. On upstream's free-block test alone the waiter stayed queued when
the shorter request finished and its blocks became reclaimable. With
`admission-wake`, the waiter retried while the longer request still ran.
A neighbour continuing prefill caused no retry. A decline that itself
increased free blocks triggered exactly one retry. Both counts are sampled
before each attempt.

The native host gate runs these three cases in a separate executable.
Linking the real KV manager pulls in device dispatch and overrides the weak
device fakes that the scheduler suite uses to inject failures. CTest checks
the fake binding in the scheduler executable and requires all three real
cache results in the same report.

Adding rad0151 as an experiment and appending it to the production patch
list resolved to the same 55 patches in the same order. Independent
compositions had the same SHA-256 over sorted relative paths, each followed
by a zero byte and the binary SHA-256 of its contents
(`2e4849ad449a598181e6e5eee15ccac4f2d9c511674d6c4d561d4666e8911c0b`).
The host fixture injects the decline. Promotion still requires a real
decline and successful retry on cards. The separate exchange parking
experiment was absent from both compositions.

## Layouts

Ran `bc-serve explain --json` on the same five production and 29 test files
with installed 2130.9.0 and the 2.14 build. All 34 succeeded on each.
Compared the complete parsed results. The engine home follows the build
and the temporary histogram directory changes on each invocation. The
only other difference was a 1–2 MiB reduction per helper on 12 layouts.
RSC56 (#4030) keeps the settings object alive while reading the small
lanes, so their storage now counts against the budget. Only Flash-Next
changed among production layouts, from 23,501 / 23,501 / 3,827 to
23,499 / 23,499 / 3,826 MiB. All card assignments and kernel lists matched.

A host-only Glimmer listing stopped at `--rank-devices` because the CPU
backend reports no PCI addresses. The stored bands cover four production
layouts and cannot expose newly declared operations. Capture every rank
on all five layouts before timing, including a fresh old Flash-Next graph
and helper kernel traces. Explain each changed selection before proceeding.

## What changed in the XTX build

* The experimental GGML dispatcher now needs 13 separate launcher units.
  Compile them through the same wrapper and track their source dependencies.
  Across 14 experimental lookup and matrix rows, the only descriptor
  changes were seven type lists gaining q4_K and seven gaining q5_1.
* The shared attention dispatcher gained a reference to the GQA16 window
  scratch calculator. Drop that branch and its four unregistered entry
  points in the XTX build. The new row takes BF16 or i8 KV. Glimmer's XTX
  ranks use GQA8 with packed bf16_i8. No recorded band selects GQA16 window.
* The schema now includes had_rotate, optional head_ratio in gdn_kkt_solve
  and optional block and keep in index_score. The gated_quant_fp8 row
  exposes upstream's new chained launch. Its XTX test-layout users are
  Flash-Next variants with a two-XTX engine. At n=384 with SiLU the plain
  FP8 path can now chain through 1,024 rows, using
  `r4dchain_gated_quant<0,false,false,1>`. Production Flash-Next uses an
  R9700 engine. Its XTX helpers load libr3d-bc then libr3d. Of the recorded
  gated_had_quant_fp8, had_quant_act_fp8, moe_gather_bf16 and moe_gemm_w4a8
  rows, had_quant_act_fp8 has a changed zero or infinite scale
  guard in quant_act_fp8_kernel. The pin check below covers it. Confirm
  all four in the first helper trace.
  The 6900 XT libr2d-bc device code is unchanged.

The gfx1100 device-symbol comparison of libr3d-bc against 2130.9.0 found
972 changed, 60 added and four removed among 5,707 old and 5,763 new
symbols. Counts include kernel descriptors. Selection matters more than
the count. In the four recorded production graphs:

| Addition | Check against XTX ranks |
| --- | --- |
| MXFP4 run | Requires sorted K=2048 and N at most 1024. NemoChonk has sorted K=4096, N=768 and token-order K=768, N=4096. Neither launches the emulated FP8 dot in this kernel. |
| Gated quantisation | FP8 variants use software conversions. The selected int8 pack uses the integer branch of q8_pack4. |
| ReLU2 group 256 | NemoChonk selects group 128. |
| Attention prefill | The new head width 256, GQA8 instantiations have no matching band. |

The generic gfx11 library builds upstream directly without the compatibility
header. For card comparison use the staged linux-radiance lane. The compile
gate unions the component architectures into RAD_GPU_TARGETS, so its
libgeneric and spechub include additional device code. The release lane
selects gfx1201 for those files and provides separate gfx11 plugins.

## Gate result

The component build, plugin ABI checks and all 130 CTest entries passed.
Those entries include 58 serving tests and an XTX plugin target with 184
checks, including recorded engine bands, helper selections, HC rows and
shadowing. The layout, coupling and rewrite suite passed 25 tests and
16 subtests. These checks cover previously recorded selections. The
staged candidate still needs a device-code comparison and fresh graphs.

## Pin transition and mandatory card checks

The single `pin-bump v2.14.0` run passed on resume. The vendor checkout
still used an obsolete remote. A process-local redirect let the pull use
the verified fork tag. The campaign mirror needed the same tag and its
ancestry before the owned-source check could proceed. Both resolved to
`9de96b5faed138c869a36611e8f269d229454c4c`. The follow-up fix reuses a
local tag matching the pin, fetches missing tags from the declared source
and reports a mirror mismatch during pull.

Compilation, the stock linux-radiance lane and the RAM-only smoke passed.
The hardware checks attached to the smoke phase also run without
`--accept`. With devices masked and no model root they could not run.
Resumed with a model root and one leased XTX. All 312 cases for
`gemm_iq8r_nt_m16_bc` passed. Across six shapes of `had_quant_act_fp8`
the host oracle found zero code or scale mismatches, including zero
groups. These are correctness checks on the stock build. The separate
admission experiment still requires the 27B activation case.

## Staged card candidate

The full suite passed with 7,259 tests, 1,046 subtests, 220 skips and
eight warnings. The release lane `radiance:stock:linux-radiance` with
`admission-wake` produced plan `66a24b6be9201e9f0541a4b5514b5c28`.
Verified the scheduler retry field was present and the exchange parking
header was absent. All 34 staged explains passed. Their differences from
2130.9.0 matched the layout comparison above.

Compared device functions and descriptors using `kernel_code_compare.py`.
All 16 staged device libraries matched the stock 2.14 lane. They also
matched the compile gate for every common target. The gate alone included
gfx1030 and gfx1100 in libgeneric and gfx1100 in spechub. libavx and
libref have no HIP device section in any of these builds.

Against 2130.9.0, the measured baseline, counts include descriptors.
Instruction comparisons allow relocation of PC-relative addresses. A
symbol change alone does not establish a change in selected kernels,
output or performance.

| Library | Target | Same | Changed | Added | Removed |
| --- | --- | ---: | ---: | ---: | ---: |
| glm.so | gfx1201 | 4 | 10 | 4 | 4 |
| libexchange.so | gfx1201 | 1315 | 631 | 40 | 0 |
| libexchange_gfx11.so | gfx1100 | 1192 | 754 | 40 | 0 |
| libgeneric.so | gfx1201 | 2503 | 215 | 184 | 68 |
| libgeneric_gfx1030.so | gfx1030 | 2537 | 181 | 184 | 68 |
| libgeneric_gfx11.so | gfx1100 | 2516 | 202 | 184 | 68 |
| libr2d-bc.so | gfx1030 | 604 | 0 | 0 | 0 |
| libr2d.so | gfx1030 | 648 | 0 | 22 | 0 |
| libr3d-bc.so | gfx1100 | 4731 | 972 | 60 | 4 |
| libr3d.so | gfx1100 | 6190 | 654 | 176 | 64 |
| libr3moe.so | gfx1201 | 28 | 0 | 0 | 0 |
| libr3moe_gfx11.so | gfx1100 | 28 | 0 | 0 | 0 |
| libr4d-bc.so | gfx1201 | 1757 | 39 | 0 | 0 |
| libr4d.so | gfx1201 | 18246 | 2776 | 1640 | 1148 |
| spechub.so | gfx1201 | 8 | 13 | 0 | 0 |
| spechub_gfx11.so | gfx1100 | 9 | 12 | 0 | 0 |

## Declaration check after the first staged build

The first suite above skipped the tests that need a source checkout. Those tests
and the card check both caught the same problem. Explain accepted NemoChonk,
but the new `moe_order` path tried to divide 512 experts evenly across three
ranks. The loader already used the layout's split. With rad0126 passing it to
both calls, the declaration fixture and the three real ranks accepted
214, 214 and 84 experts at offsets 0, 214 and 428.

The rebuilt admission candidate, plan `3283b3c6b9c3631630bf6cf497683292`,
passed all 34 explains with the same differences. The device comparison above
was repeated on that build. All counts were unchanged. The packaging preview
also passed against the pinned checkout.

On the production Nano container, `rad-info -v` lists 512 gate/up and down
pairs on each of 28 routed layers and another 512 on the draft head. Every
pair has the same MXFP4 encoding with a scale per 32 values and the same
4096 × 768 and 768 × 4096 shapes. Each layer therefore has one rate.
`moe_order` skips the permutation and the original labels still apply.
At 1,671,168 bytes per tensor the encoded expert payload including the
draft head is 20,742,537,216 bytes per XTX and 8,141,930,496 on the R9700.
This matches the baseline's 19.32, 19.32 and 7.58 GiB after rounding.

### Live graph comparison

Compared device bands, priorities, geometry and multiplicities from
`debug-graph` on 2130.9.0 and the rebuilt candidate on all eleven engine
ranks of the four production layouts without helpers.

- NemoChonk matched throughout (146, 146 and 169 distinct bands).
- 27B and Qwen4 kept their kernels. The GDN solve now declares the ratio
  of value heads to key heads, 3 and 2 respectively.
- Glimmer replaces 52 pairs of sigmoid multiplication and Hadamard
  quantisation per rank with 52 `gate_had_quant_i8g` operations. The
  architecture selects the combined kernel when available. Group size
  is 256, width 1,024 on each XTX and 2,048 on the R9700. Check the
  resulting codes and scales directly before drawing timing conclusions.

| Addition | Second check on live XTX ranks |
| --- | --- |
| MXFP4 run | Sorted K=4096 and token-order K=768. Neither meets K=2048. |
| Gated quantisation | The selected gated pack in libr3d-bc uses int8. No plain FP8 gated pack is selected on these engine ranks. |
| ReLU2 group 256 | Nano still uses group 128 for the rotated ReLU2 pack. |
| Attention prefill | Qwen4 does use head width 256 and GQA8. Its block-size-4 i8 prefill selects `attn_prefill_h256_gqa8_bs4_i8` from libr3d, outside the added libr3d-bc forms. |

### All shipped layouts

Both releases declared 32 of 34 layouts in the first sweep (58 engine
ranks, including all five production layouts). The listing for a helper
layout covers only its engine. Two test layouts need separate explanation.

- `flashnext-tp2xtx-bf16i8` lacks XTX device attention at head width 256,
  GQA12, page size 4 and bf16_i8 on both releases. This is the existing
  RSC56 gap.
- `qwen27b-2xtx` uses wht6. The sweep forced explicit rank devices, which
  rad0016 refuses with that wire. With normal uniform placement both
  releases declared both ranks. Only the GDN ratio (3) changed. The
  guard stayed on.

The Flash-Next production engine adds GDN ratio 3 with the same winner.
Across the other 27 test layouts the only differences beyond the GDN
ratios and Glimmer gate fusion were two R9700 selections in libr4d.

| Layout | Reason |
| --- | --- |
| `glimmer15-tp3-iq8r` | The new GQA16 window decode row for i8 has priority 70 over the old window row's 50. Its limit of 256 query-head pairs covers query lengths through 16. |
| `nemochonk-r9700-bf16head` | The rotated int8 branch in `rad_linear.h` now accepts group 256 at width 12,288. Four clamped ReLU2 and quantisation pairs become four fused operations. |

Recomposing the PR's production list plus `admission-wake` and the same
list with the patch promoted produced identical trees. Compared with
the staged source the only change is the generated test
`tests/bc_kv_layout_contract_test.c`, whose ABI assertion now expects 54.
No engine, plugin or kernel source changed after the rebuild.

## Admission experiment on the rebuilt candidate

The three-card 27B test used a 65,536-token pool. After warming a 30,720-token
prefix and forcing it into RAM, two other requests ran together. A used
28,672 input and 512 output tokens, B used 18,432 and 4,096. The returning
request W appended 64 tokens to the prefix and requested 32 greedy tokens.

At the last decline the scheduler logged 1,139 free blocks and 1,139
reclaimable. At the successful retry free blocks had fallen to 1,078
but reclaimable blocks had risen to 2,902. Free blocks alone would not
have caused this retry. A ended at 90.05 s, W returned text at 91.42 s
and finished at 91.92 s, and B ended at 129.36 s.

W reused 28,672 tokens versus 16,384 in the 2130.9.0 control, a further
12,288 tokens on this request. Its reply differed from the solo reply.
It matched the control with 28,672 tokens already in VRAM beside another
decode. The same-shape comparison was chosen after seeing the solo
difference. On 2130.9.0 the VRAM reply beside another decode also differed
from solo, while the shorter restored hit matched solo. The two versions
also differed on the solo reply. These checks establish activation and
agreement at matched load and cache length. Overall quality still requires
the separate KL check.

## Source-backed suite

With the clean v2.14.0 checkout in `RADIANCE_SRC` and the composed
source in `BC_RADIANCE_SRC`, 7,384 tests and 1,058 subtests passed,
89 tests skipped and eight warnings were reported. The earlier missing
source hid the packaging and declaration failures. The suite now calls
out source-dependent skips. Tests requiring built libraries have their
own component gates.

## Device checks on the admission candidate

### Glimmer gate fusion

With sigmoid, group 256 and seed 79, the fused gate and the separate
BF16 multiply and Hadamard quantisation produced identical codes and
FP32 scale bytes, including zero groups. Both tests used 1, 4, 8, 16,
32, 128, 512 and 2,048 rows. The XTX used width 1,024 and the R9700
used width 2,048. The output buffers started with different contents.

The original two-device probe passed on the XTX but crashed on the
host on device 1. It reproduced after a clean 2130.9.0 health check.
The debugger stopped in HIP at the null-stream launch of the first
plain multiply in libgeneric, before either quantiser ran. The R9700
result above comes from the explicit-stream probe with only that
device visible. This isolates the crash to the probe's launch path.
It does not distinguish device numbering from stream selection.

### 27B quality run stopped on the R9700

The four-document KL run on the candidate faulted during prefill.
2130.9.0 completed it. The first two repeats also faulted. The second
repeat requested chaining off but logged it on, so it cannot test the
effect of chaining. The two queues reported a two-shot all-reduce and
`gemm_8a8_prefill_kernel<0,256>`. These are the oldest unfinished
packets, which need not include the instruction that faulted.

The all-reduce input address is 287 × 5,120 × 2 bytes beyond the
GEMM output base. This fits a cut between sequences. A single sequence
would cut at a multiple of 64. The h256 GQA6 page-16 BF16/i8 attention
forms on the R9700 have identical instruction bytes in both builds.

For the GEMM, K = 4,096 and N = 5,120. The candidate uses 304 private
bytes per lane against 232 before. Direct AQL launches used both
libr4d and libr4d-bc code objects from each build, 200 repetitions
per size and scale family. Each output had a 1 MiB guard on each side.

| Dispatch | GEMM launches | Result |
| --- | ---: | --- |
| Wait for a nonzero private-memory fill (320 bytes per lane) | 4,800 | Stable |
| Immediately after a 144-byte fill, barrier clear and set | 9,600 | Stable |
| Two queues with separate outputs, after the larger fill | 9,600 | Stable |

No guard changed. With signed inputs and power-of-two scales all
outputs matched across builds. With positive inputs and ordinary
scales, 6, 42 and 48 elements differed by one BF16 rounding step at
287, 1,761 and 2,048 rows respectively. Each build repeated exactly.
These tests omit the engine's recorded dispatches and the cross-card
exchange. They do not clear the failed quality run.

### R9700 IQ8R prefill workaround

The private gfx1201 build of `libr4d-bc` restores the complete 2.13.0
prefill header. Both copies of `gemm_8a8_prefill_kernel<0,256>` match
2130.9.0's `libr4d` byte for byte (11,992 bytes each, SHA-256
`d58df10c9717c0a83c722591f47ed3e2a15825dddaa2f325e57d262bd5880e06`).
The kernel descriptors also match after normalising the entry offset.
The staged candidate retains the previous 2.14.0 `libr4d.so` unchanged.

The component tests and the loaded registry comparison pass. The ten
existing rows keep their order and contracts. The added
`gemm_iq8r_tiled_bc` matches `gemm_iq8r_tiled` in priority (40),
constraints, hooks, concurrency (1) and chaining (0). The earlier plugin
wins for the same eligible shapes. The M16 row keeps priority 60.

Expected changes from the previous candidate's saved graphs follow.
Counts refer to selected bands, excluding summary lines. These are
predictions for the next graph run.

| Layout | Rank | Tiled bands |
| --- | ---: | ---: |
| Production Glimmer TP3 and test Glimmer TP3 IQ8R | 2 | 750 each |
| Production 27B TP3 long Q8 and tests long Q8 BF16 and Q8 capacity | 2 | 576 each |
| Test NemoChonk R9700 BF16 head | 0 | 304 |

The other listings show no such selection. The failed 2-XTX 27B
declaration gave no graph. A fresh graph comparison and the four-document
27B quality run are still required. Restoring the released kernel does
not establish the cause of the device fault.

## Glimmer long prompts

The 2.14 recording fixture reproduced the failure before the fix. When
a layer declared `gate_had_quant_i8g`, the pipeline issued two null
handles and the output projection read unwritten `attn_out.q8` and
`attn_out.s8` buffers. The serial path already used the fused operation.

With the updated rad0128 header and tests, `museglimmer_test` passed
227,043 checks in 50 cases. The fixture checks both 1,024-row pieces on
the three ranks with 8, 8 and 16 query heads. It compares the issued
handles against serial execution apart from exchange and length trimming,
checks code and scale offsets, exercises both unfused alternatives and
verifies that a control vector keeps the step serial. These checks cover
dispatch and buffer addressing. Numerical agreement still needs a card run.

As a negative control, using the shared activation's `cg()` instead of
`g8` failed 192 offset checks. On a 1,024-column IQ8R shard the second
piece started at scale 8,192 instead of 4,096. Only the layer's copy
has `q8_fed` set, so the shared activation must use its INT8 group size.
