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
