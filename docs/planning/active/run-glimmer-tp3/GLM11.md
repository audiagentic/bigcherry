---
id: GLM11
order: 14
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-21T06:59:33.502703+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
priority: P1
work: L
---

# Retire the gfx11 shim: native gfx1100 code for every libr4d unit still built through it

## Description

**Later.** The owner decided on 28 December 2026: the kernels that are faster stay as they are, on the compatibility headers, and none is
rewritten for the RX 7900 XTX. The item stays open and its acceptance criteria are unchanged, but nobody works on it now. Look at it again when
upstream's RDNA3 kernels improve, or when a fork offers a faster kernel or one upstream lacks. [RUM71](../patching-radiance-upstream/RUM71.md) keeps looking for those. No new unit goes
through a compatibility header in the meantime.

Owner rule (2026-12-21, restated 2026-12-23): no shims and no facades. Shared source means one kernel source with a native path for each card, chosen at compile time (docs/reference/engines/radiance/KERNEL_LIBRARIES.md rule 2). The compiled inventory below supersedes the earlier source counts. Keep the current faster implementations and record any new upstream comparison before proposing a switch.

## Steps

### Compiled inventory at 118324c40 (28 December 2026)

**No additional loss-free switch is established.** Keep the faster kernels. The 26 W2A8 comparisons all favoured upstream and #3995 already removed the local row. The combined serving checks for the earlier switches are in [#3976's evidence](../../../evidence/2026-12-28-glm11-upstream/README.md). A missing comparison is an open question.

Count each HIP object once per target. The stock lane `770bc3a82131413279d755f562908a40` has the same kernel sources, build rules and shim headers as this revision. Its Ninja dependencies show **21 shipped objects** (10 XTX compute, 10 XTX exchange, one RX 6900 XT helper) and **eight experimental objects**. An include alone does not prove a conversion runs. The totals exclude tests, header search paths, inactive preprocessor branches and host-only CMake rules.

1. On the next upstream change, run `ninja -C <component-build> -t deps` and group dependencies under `engines/radiance/shim/` by output object. Check generated `units/*.hip` and forced includes against each target's CMake sources. Use `nm -g --defined-only` to map launch and scratch symbols back to the object defining them.
2. For the ten `libr3d-bc` objects and `libr2d-bc/moe_unit`, use the row table below. The `moe` object also supplies run maps used by `moe_iqr`. The `attn` object defines row 53 even though the registration lives with GQA8. Neither `libr4d-bc/had_quant_act_fp8.hip` nor the shared IQR GEMM contributes a gfx1100 shim object here. Their gfx1100 includes are inactive on the gfx1201 target.
3. Keep the following ten `libexchange_gfx11` objects together. None has a comparable standalone upstream timing under the shipped protocol. A candidate must preserve the wire format, operation order, waits and store completion on every participating card. Compare a whole exchange including any fused work before replacing it.

| Exchange objects (omit .hip) | Dependency |
|---|---|
| `r4d_ar_entry`, `r4d_fused_quant`, `r4d_quant_act_fp8` | The dispatcher links both quantizer helpers. |
| `r4d_ar_gather_2rank`, `r4d_ar_gather_Nrank` | Gather participants must agree on the protocol. |
| `r4d_ar_oneshot_2rank_exact`, `r4d_ar_oneshot_2rank_wht6`, `r4d_ar_oneshot_Nrank_exact`, `r4d_ar_twoshot_Nrank_exact`, `r4d_ar_ln_had_quant_i8` | Compare matching rank counts and exact, compressed or fused operations separately. |

The experimental targets have no production timing decision. Keep them out of the shipped comparison. In `libr3d-exp` the six objects are `i8a8`, `r4d_ds41_elem`, `r4d_ds41_sparse`, `r4d_ds41_ggml`, `r4d_ds41_ggml_mr` and `r4d_ggml_wmma`. In `libr2d-exp`, `r4d_moe_mxfp4` and `r4d_nemochonk_elem_bf16` use the same forced `r3_compat.h` as the shipped helper. Evaluate an experiment against native upstream only if proposed for promotion.

4. Reopen a switch only with matching format, geometry, scratch and chain behaviour. Measure both orders at served sizes and weight by actual launches. Check accuracy and run one paired serving comparison per affected layout. The [rank-zero screen](../../../evidence/2026-12-28-glm11-upstream/screen.md) includes declared alternatives, so its sums alone cannot decide a mixed result. Do not replace a faster unit with a new compatibility layer or move emulation into a rewrite rule.

### Why each unit stays (28 December)

Rows are numbered as in the inventory below. "Upstream takes n times as long" is device time on one RX 7900 XTX with Radiance
2130.7.0, summed over the recorded shapes or over one step at each size ([measurements](../../../evidence/2026-12-28-glm11-upstream/README.md)).
Figures of 23 December are from 2.12.1 ([that run](../../../evidence/2026-12-23-glm11-m0/README.md)).

| Unit | Row | Used by | Reason |
|---|---|---|---|
| `i8a8` | 14 | Qwen4, NemoChonk | Faster: upstream takes 1.4 to 1.5 times as long |
| `i8a8` | 16 | 27B, Glimmer | Faster: upstream takes 1.3 to 1.4 times as long |
| `moe` | 19 | Qwen4 | Faster: 1.3 to 9 times on 23 December |
| `moe` | 32 | BF16 experts | Faster: 1.4 to 19 times on 23 December |
| `moe` | 33 | Flash-Next helpers, Qwen4 | Faster: 1.44 times in the median on 23 December, slower at 2,048 rows of one shape |
| `moe` | 66 | Flash-Next helpers | No upstream version for the stored format `w4nl64a8h` |
| `moe` | 2 | NemoChonk | Faster up to 256 rows, and limited to them |
| `moe` | 4 | NemoChonk | Local scatter wins narrowly overall on the recorded 164-expert split. Upstream takes 1.02 times as long in both orders |
| `moe` | 20 | W4 experts with INT8 activation | On the Flash-Next TP2 fixture, local wins both shapes at eight rows. Upstream wins both at 2048 and takes 0.74–0.75 times as long for up and 0.46–0.47 for down across the five sizes |
| `moe` | 31 | Qwen4 router | Local wins through 16 rows. Upstream wins at 32 and 64 and takes 1.19 and 1.18 times as long overall |
| `attn_h128_gqa4` | 24 | the 27B's draft | Faster: upstream takes about 39 times as long at 1, 2 and 4 rows |
| `grouped_r4d_moe_mxfp4` | 0 | NemoChonk | Down product 2 to 4 times as fast at 8 to 32 rows on 23 December. Kept with rows 7 and 9; the served comparison was mixed |
| `grouped_r4d_moe_mxfp4` | 1 | NemoChonk | No upstream version of the fused product and squared ReLU |
| `grouped_r4d_gdp` | 5 | NemoChonk | Faster: upstream takes 2.3 times as long and needs 29 MB of scratch |
| `grouped_r4d_router_sigmoid` | 3 | NemoChonk | No upstream version with the correction and top-10 scatter |
| `attn` | 21 | BF16 test layout | Upstream/local is 1.02/0.99. Ours needs 38 MB of scratch against 67 MB and has the prefill split the layout uses |
| `attn` | 53 | INT8 test layouts | Faster: upstream takes 3.3 times as long |
| `attn_h128_gqa8` | 50 | INT8 test layouts | The 21-case screen sums to 2.14× and 2.08× upstream/local. Individual sizes are mixed |
| `attn_window` | launch and scratch for the packed window row | Glimmer | No upstream version for the 16/8 cache |
| `moe_iqr` | 18 | IQ4R test layout, helpers | Accuracy: part of the owned IQR set, [KSR05](../../../evidence/2026-12-28-ksr05-closing/README.md). No speed claim |
| ten exchange units | libexchange_gfx11 | 27B, Glimmer, NemoChonk, Qwen4 | Every rank must run one protocol. Upstream's rows use another and cannot meet a gfx1201 rank |
| expert unit of `libr2d-bc` | W4 | Flash-Next's helper on the RX 6900 XT | No upstream version for `w4nl64a8h` |
| the same unit | gather, INT8 | the same helper, Qwen4 helper trials | Gather upstream/local is 1.14/1.13 at width 2560 and 0.40/0.40 at 2048. Local wins through 128 rows at 2048. INT8 at 1024 × 2048 is 0.86/0.87 and at 2048 × 512 is 2.03/2.04. Keep the pair. |

[Remaining comparisons](../../../evidence/2026-12-28-glm11-gaps/README.md) on 2130.7.0 cover both library orders. Row 45 (`s09_gemm_w2a8`) leaves the XTX plugin. Upstream won all 26 cases across 27B, Qwen4, Glimmer and NemoChonk. The four sums of upstream time range from 0.48 to 0.56 times local time.

All 26 W2A8 output hashes agreed with valid activation sums and zero points. The 27B accepted 156/658 (23.71%) in the earlier #3976 run, 172/652 (26.38%) on stock 2130.8.0 and 177/666 (26.58%) with the upstream projection. The last two differ by 0.20 percentage points, treated as run variation. NemoChonk accepted 188/207 against the earlier 188/210. Both models answered the Paris canary and reproduced the fixed greedy text. These starts establish no serving speed gain.

### If the work is taken up again

The item stays open until no unit includes a compatibility header (Acceptance Criteria, unchanged). One branch at a time.

1. Done: rows 22 and 23, the 27B's prefill and decode with the 16/8 cache (#3965, #3961).
2. Done (#3976): upstream's RDNA3 kernels replace ours where they cover the shape and are no slower overall. It removed
   units. It does not close the item.
   The same pull request took the rows KSR05 judged: six deletions (`to-upstream` in `shadows.toml`) and three size limits, listed on
   [its closing page](../../../evidence/2026-12-28-ksr05-closing/README.md). One served comparison per changed layout covers them all.
3. Set aside by the owner on 28 December: rewrite the units that stay as native code for their card, one pull request each. Order
   below: first what the 27B and Flash-Next use.
4. The item closes when the last header in `engines/radiance/shim` that imitates another card's instructions is deleted.

| Order | Unit | Rows (numbers of the inventory below) and who uses them | Note |
|---|---|---|---|
| a | dead includes, one small pull request | The gfx1100 branch in `libr4d-bc/had_quant_act_fp8.hip` is unreachable on its sole target, gfx1201. Check the owned IQR source against the final 27B draft decision before removing any gfx1100 path. | Remove, do not rewrite. Built kernels identical, so no card run |
| b | `i8a8` | 16: 27B and Glimmer. 14: Qwen4, NemoChonk | Matrix products of the decode step |
| c | `moe` on the XTX | 33, 66: Flash-Next helpers. 2, 4, 19, 20, 31, 32: NemoChonk, Qwen4 | Keep the shared run maps that `moe_iqr` calls |
| d | MoE unit of libr2d-bc (`r3_compat.h`) | Flash-Next's helper on the 6900 XT | See the RX 6900 XT section |
| e | `attn_h128_gqa4` | 24: the 27B's draft | Upstream has the shape and is slower |
| g | exchange units, ten wrappers | 27B, Glimmer, NemoChonk, Qwen4 | KSR13 is closed, so they belong here. Eight show no matrix or conversion call: test removing the includes first. All ranks change together |
| h | `grouped_r4d_moe_mxfp4`, `grouped_r4d_gdp`, `grouped_r4d_router_sigmoid` | 0, 1, 5, 3: NemoChonk | |
| i | `attn` (21, 53), `attn_h128_gqa8` (50), `moe_iqr` (18) | test layouts only | Judge deletion again before any rewrite |

Keep `attn_window` for a separate native rewrite. Its object supplies both `bc_rad_attn_window_h128_gqa16_b16i8` and the scratch callback for the packed window row.

Before b starts, check the order of the remaining units with launches per step times isolated kernel time, from the graphs and timings already
saved. No new card run for that. Units of libr3d-exp are experimental: rewrite one only if it is promoted, otherwise delete it with its
experiment.

**Each unit is kept only if it is correct and no slower:**

```text
native form of the unit, wrapper and its includes removed in the same pull request
output on every shape the layouts launch: byte-identical, or an error against the reference no larger than before
time: total over those shapes, each counted as often as it is launched, no higher
scratch, group memory, chain and row order: unchanged, or the change is explained
one served A B B A of the layouts that use it, unless the device code is identical
fails: the old unit stays on main, the attempt and its numbers go in the notes, next unit
```

A unit that fails keeps the item open. It is tried again in another form; the acceptance is not lowered for it.

### Which kernel stays on the XTX (owner, 28 December)

Upstream's RDNA3 kernels are the default. One of ours stays only where upstream has no version for the shape, or where ours is
faster overall across the sizes our layouts use. The speed of the model must be no worse.

- **Overall** is the total time over the sizes the layouts launch, each counted as often as it is launched. A slower point alone
  no longer keeps a row, and a faster point alone does not either.
- **The model's speed** is checked by a served comparison of the layouts that use the row, prefill and decode, unless the code
  is identical.
- An upstream kernel must also stay within the accuracy bound of the unit, as before.
- A row whose weights are stored in another layout is all or nothing.

This replaces the rule of 23 December and its result for M2, and the rule of 26 December. Rows to judge again, all still on
main: `gemm_bf16_nt_m16_bc`, `bc_gemm_iqr_tiled`, `bc_gemm_iqr_nt_m64`, `gemm_i8a8_tiled_bc`, `gated_had_quant_i8g_bc`,
`attn_prefill_h128_gqa8w_i8_bc`, and of M3 `had_quant_act_i8g_bc`, `gated_had_quant_iq8r_bc` and the h256 gqa6 bf16 prefill. The
first six were kept for a few slower points, so upstream is expected to take most of them. The old times are from
2.12.1; the table measures 2.13.

### All steps

1. Inventory (card-free, first): every shimmed unit with its headers, the operations and configs that reach it, and its share of step or prefill time where a profile exists (else 'not measured').
2. Delete units no shipped or candidate config reaches (restore point recorded).
3. Order the rest by that share. One unit, one PR: native code for the card, proof, then remove its wrapper and any header nothing else includes.
4. Done so far: int8 GEMM, MoE W4, hc_bf16, h256 gqa6 launch site; Glimmer global and window prefill and gqa-8 int8 prefill take the exact native form. Confirm each no longer includes a shim header before counting it.
5. GLM09's gqa-8 bf16_i8 rows are written native under this item, not through a shim.
Owner: bigcherry-2, after the KSR05 split. No new unit goes through a shim in the meantime.

6. From KSR09 (closed 2026-12-24): after classes A and B, read the `kernel-reach` report again and decide whether any template family left is worth a second removal pass.

### XTX host units after KSR05

First remove the generated keyed wrapper and five translation units that only include an upstream implementation. The keyed allocation unit uses host HIP calls. It has no device arithmetic to translate. The registered callbacks are unchanged. Preserve link order so the row and hook tables can be compared by index.

```text
for each existing input slot in the XTX target:
    layout, shapes -> libhalo/halo_fp8_layout.cpp, libr3d/r3d_shapes.cpp
    fuse -> libr4d/r4d_fuse.cpp
    residual shapes and layout -> libr4d/r4d_shapes.cpp, libr4d/r4d_fp8_layout.cpp
    keyed -> libr4d/r4d_keyed.hip, default visibility on this source alone
keep the version script and the hidden target preset
load each library, look up rad_plugin_freed and call with an empty range
compare all exported names, ordered registration fields and device functions
```

Stop if any field, symbol or kernel differs, or if the cleanup callback cannot run. Check the built XTX plugin without starting a model. In a separate change test redundant compatibility includes against the same baseline. Before native replacements, inventory the remaining units by row and layout. Leave the prefetch shadow decision with KSR05 step 3 and the IQ8R timing work with GLM16.

### XTX compatibility includes

Use each built translation unit's compiler flags and pinned inputs. Preprocess and compile the device side after omitting candidate headers, then compare the linked library with the same source and flags before the change. A syntax check alone misses unsupported gfx12 builtins. Keep a provider when it supplies a required builtin, type or specialization. Compile unmodified files directly where no include remains. Keep source order, flags and launch hooks unchanged.

```text
for each gfx1100 unit with compatibility headers:
    remove direct includes that have no consumer or already come from a required header
    compile for the actual target and restore any provider required by lowering
compare device functions by name, ordered row fields and dynamic exports
on any changed function, retain that unit's original includes and compare again
remove only the matching boundary entries and run the built XTX checks
```

This is a build cleanup. Changes to selection, arithmetic or native implementations need separate review and measurement.

### Detail of the open steps (27 December, checked against the code by codex-rum64-212)

Regenerate the list from actual build units including dense/units.cmake and the new exchange library. The boundary guard counts include edges, not reachable kernels. Separate helper settings (KSR08), exchange protocol (KSR13) and device compatibility operations. Map each remaining wrapper to its card, selected rows and production or test users before removal. Prioritize dead wrappers and exact existing native equivalents. Record the restore commit, compare chain, scratch and device code, remove only unused headers and reduce the guard counts in the same PR. A changed kernel needs a focused byte and timing comparison on its affected shapes. Move IQ8R 17–64 and junction speed work to GLM16. No new broad profiling.

### XTX compatibility inventory after #3952

Use the indexed, zero-based row sequence of `libr3d-bc` at ca1e4205c. The 78 descriptors and all 8,029 GPU functions agree with 937e935aa. Row numbers below refer to that snapshot only. A row can use more than one translation unit.

G = glimmer15-tp3-iq8r-bf16i8, N = nemochonk-tp3-xtx, L = qwen27b-tp3-long-q8, Q = qwen4-tp2-xtx-iq8r, F = flashnext-4gpu (XTX helpers only). Match device bands to the provider and row in order, including the worker's own selections. A declaration is evidence of use even if no launch was profiled. Timing shares for this build are unknown.

Use the union of the 27 December G and 26 December Q rank-zero graphs (Q changed only the port), 23 December L and Q rank declarations, NCK25 P declarations, the production graph fixture and Flash-Next helper fixture. Earlier N graphs predate 16/8. Count any positive observation conservatively, including old splits. The plugin sequence can rule out a row but cannot prove a launch. Resolve unknowns at the next ordinary start, recording both XTX ranks, verification, vision and helper bands. Never drop a unit on absence from a graph alone.

| Group | Unit | Registered rows or link dependency | Production evidence | Remaining dependency and native alternative |
|---|---|---|---|---|
| 1 | model_bf16 | 27–29, 75 FP8 and packed KV stores | L 27–28, N 28 in declaration, others unknown | FP8 conversion. Generic FP8 store alone cannot replace the packed stores. |
| 1 | s09_gdn_rec | 41–43 recurrent and two conv updates | Q L 41,43 | FP8 conversion. Stock recurrent and conv rows exist. Check fused output and chain. |
| 1 | had_quant_act_fp8 | 9 group-32 activation, 25–26 int8, 68 rotated FP8 | N 9, N Q L 26, F 68 | FP8 conversion. Stock activation rows exist. Preserve the helper's rotated entry and scale. |
| 1 | fused_quant | 34–40 gate, gated and norm quantisation, 67 gated helper | Q 34,37, L 35,37–38,40, G 38,40, F 67 | FP8 conversion. Native gated trial parked in GLM15 6e. Stock gated IQ8R lacks the chain. Keep its small steps too. |
| 1 | grouped_r4d_nemochonk_elem_bf16 | 6–8 GDP gate and ReLU², 10–13 residual reads and write | N | FP8 conversion. Stock has single reads and a write. No proven replacement for the dual read. |
| 2 | s09_gdn_scan | dimensions for 41–43, no scan row | Q L through the recurrent launcher | BF16 matrix. First isolate the dimensions helper and prove geometry equality. |
| 2 | s09_gemm_m64 | 44 BF16 m16 forwards directly to the m64 launcher | G N Q L launch m64 at 9–16 rows | BF16 matrix. Stock m64 WMMA exists. Preserve the m16 launch decision. |
| 2 | s09_gemm_w2a8 | 45 W2A8 | G N Q L | Integer matrix. Stock W2A8 m16 and tiled paths exist. |
| 2 | grouped_r4d_gdp | 5 GDP update | N | BF16 matrix. Stock GDP update exists, M0 favours ours. |
| 2 | grouped_r4d_router_sigmoid | 3 sigmoid top-10 scatter | N | BF16 matrix. No equivalent combined stock row established. |
| 2 | bc_iqr_gemm | 70–71 IQR m64 and tiled | L | Integer matrix in shared IQR. Stock IQR rows exist. Preserve the gfx1201 build. |
| 2 | grouped_r4d_moe_mxfp4 | 0–1 MXFP4 and fused ReLU² | N | FP8 conversion and matrix. Native dot and gate paths cover only part. Stock plain MXFP4 cannot replace the fused row. |
| 2 | i8a8 | 14–17 int8 narrow, tiled, IQ8R narrow and multi | N Q 14–15, G L 16, Q 17 | Integer matrix. Native IQ8R trials cover limited widths. GLM16 owns speed decisions. |
| 2 | moe | 2,4 inverse gather/scatter, 19–20 int8 and W4, 31–33 router, expert and gather, 66 W4 | N 2,4, Q 19,31,33, F 33,66 | Integer and FP8 matrix plus native helpers. Stock covers parts. Keep the shared run-map launchers for moe_iqr. |
| 3 | attn_h128_gqa4 | decode and scratch behind 24 | L | Attention primitives and E4M3 conversion. Stock FP8 decode exists, M0 favours ours. |
| 3 | attn | 21–23 H256 GQA6, 24 FP8, 53 query-row | L 22–24 | Attention specialization and conversion. Stock BF16 and query-row alternatives do not establish packed parity. |
| 4 | hc_pristine | 47 BF16 HC read | Q uses E4M3 mix, F only runs helper operations, G N L have no BF16 HC read | Conversion, transpose and BF16 matrix. Stock hc_read_bf16 exists. All three Flash-Next TP2 tests select 47. |
| 4 | attn_h128_gqa16 | 59 int8 decode fallback above eight query rows and scratch | G has GQA8 and packed KV | Attention specialization. Stock GQA16 int8 decode exists. Test G TP2 needs the wide case. |
| 4 | attn_window | 60 window GQA16 int8 | No production GQA16 int8 window | Window specialization and conversion. Stock matching window row exists. Test G TP2 needs it. |
| 4 | attn_h128_gqa8 | 50 int8 prefill | G uses packed 54 | Attention specialization. No exact stock H128 GQA8 int8 prefill identified. Test G TP3 int8 needs it. |
| 4 | attn_h128_gqa8w | 52 window int8 prefill and link helpers | G uses packed 56 | Attention specialization. Stock window and decode exist, verify prefill separately before changing test G. |
| 4 | attn_h128_gqa2w | no independent row, referenced by attn | No registered GQA2w row | Attention primitives. No standalone row to substitute. Remove the caller reference first. |
| 4 | attn_h128_gqa3 | no independent row, referenced by attn | No registered GQA3 row | Attention primitives. Stock relative attention is a different contract. |
| 4 | attn_h128_gqa4w | no independent row, referenced by attn | No registered GQA4w row | Attention primitives. No standalone substitute. Keep distinct from 24. |
| 4 | attn_h256_gqa2 | no independent row, referenced by attn | No registered H256 GQA2 row | Attention primitives. Stock decode exists but cannot resolve the internal symbols. |
| 4 | moe_iqr | 18 IQR experts | Q uses int8 experts. Test qwen4-tp2-xtx-iq4r selects moe_gemm_iqr under the old name. | Integer matrix. Stock moe_gemm_iqr exists. Compare restrictions before any deletion. |
| KSR13 | exchange ar_entry | exchange rows 0–10 and lifecycle hooks | Q 0,1,5,6 and G N L 7–9, no eight-rank layout | Host dispatch. Check wrapper removal separately from the wire algorithm. |
| KSR13 | exchange ar_gather_2rank | exchange 0 | Q | Peer gather. Stock two-rank gather exists. |
| KSR13 | exchange ar_oneshot_2rank_exact | exchange 1,5,6 | Q | Exact sum and HC writes. Stock exact sum alone does not cover the fused rows. |
| KSR13 | exchange ar_gather_Nrank | exchange 7 | G N L | Peer gather. Check three-rank scratch and order. |
| KSR13 | exchange ar_oneshot_Nrank_exact | exchange 8 | G N L | Stock exact sum exists. Retain host flag semantics. |
| KSR13 | exchange ar_twoshot_Nrank_exact | exchange 9,10 | G N L 9 | Stock exact sum exists. It does not establish the same ownership, duplex or once protocol. |
| 4 | exchange ar_oneshot_2rank_wht6 | exchange 2,3 | Only Q has two engine ranks and it uses exact wire | Stock WHT6 exists. Check linked support functions before removal. |
| Unknown | exchange ar_ln_had_quant_i8 | link dependency of ar_entry | No direct table row | Check the fused norm path before trimming. |
| Unknown | exchange fused_quant | exchange 4 via ar_entry and internal helpers | No positive match for 4 | FP8 conversion as in fused_quant. A standalone norm does not cover the collective. |
| Unknown | exchange quant_act_fp8 | internal quantisation dependency | No direct row | FP8 conversion as in had_quant_act_fp8. Check the linked symbols. |

Exchange numbers use the separate libexchange_gfx11 sequence. KSR13 owns those wrappers. All ten include the conversion, integer and FP8 matrix headers. The eight ar units show no direct gfx12 matrix or conversion call in their bodies. Check indirect uses during device lowering before removing any header there.

Group 1 requires conversion or transpose alone, 2 matrix operations, 3 attention and 4 no production match for the specified geometry. Group 4 is a review queue. Before deletion, prove every test and helper path still has a GPU row and no linked caller remains. Compare chain, scratch and selected geometry, then apply the M0 parity and time checks on the affected shapes. An old M0 win does not by itself authorize a switch.

Direct builds 30, 44 and 46 no longer include compatibility headers. Same-card HC reads 48–49, H128 int8 launchers 51, 58–59, generated packed readers 54–57, 61–65 and 72–74, W4 GEMV 69 and packed stores 76–77 have no direct gfx11 shim. Row 59 still calls the fallback above. Keep prefetch selection in KSR05. See [the removal log](../../../reference/engines/radiance/REMOVED_KERNELS.md) for the M0 handovers and restore points including #3624, and #3859 and #3950 for unreferenced launchers and host wrappers. Experimental rows remain outside production.

### A1 and A2 design

A1 moves the existing E4M3 functions unchanged to a gfx1100 header. The five group 1 units use named calls in the private XTX source tree. Match the pack call sites in model, GDN, quantisation and their shared q8 header with counted rewrite blocks. The fused and elementwise producers both use q8. Keep current callers on other cards and the installed upstream tree unchanged. Fail on source drift. The compatibility header includes the same implementation for units that still need other emulated operations.

    extract the exact pack and unpack functions once
    for each of the five producers:
        compile its private source with named conversion calls and no shim
    compare all gfx1100 functions, indexed row descriptors and exports
    stop on any difference and run the built plugin checks

A2 isolates the GDN dimension check and removes references to H128 GQA2w, GQA3, GQA4w and H256 GQA2 only after proving no registered row can enter those branches. Reject a change to any retained function, exported symbol or row. Match each removed function to an unreachable object. Preserve the m64 launcher, which runs for row 44. Neither step needs a model start on that proof.

## Detailed Solution & Technical Design

Per unit, choose the smallest native form in this order: (a) upstream's own unit for that card does the job: use it and delete ours; (b) the unit already has a native form selected by a launch-site option: select it and drop the header; (c) our own kernel source for the card in the component. Not an option: a new .rw layer over another card's text that still needs the imitation header.

An upstream unit of the same card included directly is not a shim. A file that only compiles for a card through substituted instructions is.

What stays default: nothing changes selection until the native row passes; the old row is removed in the same PR (no switch, no fallback). If a native form cannot match, the unit stays, is listed with the reason and goes to the owner.

### RX 6900 XT helper (gfx1030)

At aab70d7a7, libr2d-bc forces r3_compat.h into three production units. The Flash-Next helper selects the rotated E4M3 input (libr4d-bc/had_quant_act_fp8.hip), gated E4M3 output (generated fused_unit from r4d_fused_quant) and grouped W4 plus BF16 gather (generated moe_unit from r4d_moe). The owned many-row W4 source already runs directly. The same MoE unit exposes I8 for Qwen4 helper experiments. The six Flash-Next configs with gfx1030 are 2xtx-rdna2-head, 2xtx-rdna2-tail, 2xtx-rdna2-tail-combine, tp2xtx, 4gpu and 4gpu-bf16i8. Individual time shares unmeasured. nck_mx.cmake forces two more wrappers only with the experimental NCK06_LATENT_PUBLISH patch (r4d_moe_mxfp4 and r4d_nemochonk_elem_bf16). No shipped Nano helper. r2_i8_tile_test.hip is a standalone test.

Start with the independent input quantiser, then gated output, then MoE. Keep the existing row ABI and validation, replace only the measured unit in each PR and trim the boundary baseline. Use gfx1030 wave32 operations and direct packed byte arithmetic. No injected headers. Compare with the installed plugin on gpu3 alone.

```
validate BF16 operands, group and launch dimensions before writes
for each row and aligned 128 columns in a wave:
    load four BF16 values per lane
    apply the ordered Hadamard butterflies locally and across lanes
    reduce absolute maximum and store the existing scale (one for zero)
    clamp and round to nearest even E4M3, store four bytes per lane
```

Disprove first on one all-zero group and a signed impulse. Stop at any difference in output bytes, scales, rejection or launch semantics. Require exact results over serving widths and row counts including tails, then graph timings with no reproducible served shape regression. Keep the current build if either fails. Coordinate a separate serving window with the lead before promotion.


### RX 7900 XTX (libr3d-bc): unit by unit (2026-12-23)

Basis: nine shipped XTX layouts, one per model, card count and wire, declared on one 7900 XTX (rank 0, step 4096, eight sessions, the layout's own kernel list, ownership and wire), once as shipped and once without libr3d-bc. The three `bf16_i8` ones (Glimmer on two cards, the 27B on two and on three) were declared at int8 and again at their real cache type. Rows and patches as at 0c3c71c01, engine 2.12.0. This gives kernel choice only, not speed.

**Result.** 80 of our 139 rows are selected by a shipped layout, ten of them only at `bf16_i8`. Three more (h128 gqa 16 int8 prefill, decode and window) are selected only with an int8 cache on two-card Glimmer, which the shipped layout does not use and local serving layouts do; they count as in use. For 72 of the 83 an upstream gfx1100 row takes over when ours is absent: libr3d for most, libgeneric_gfx11 for the hyper-connection read, the expert gather and the IQR experts. The eight split-cache rows have none on any card library: without them attention and the store fall to the CPU reference library (libref), which loads without an error. Three more have none, and the graph changes form without them: `moe_mxfp4_relu2_fp8_nck_bc`, `router_sigmoid_gemm_topk_scatter_nck_bc`, `wres_read_had_quant_i8g_dual_nck_bc`. No row in class A is selected at either cache type. So most units are a measurement followed by a deletion. Few need new code.

#### Traps

1. **The split KV cache has a hidden second type.** With `bf16_i8` the 27B keeps its drafter's cache in E4M3 (`native_cache_over_packed`, arch/qwen35_fp8). `attn_decode_h128_gqa4_fp8kv_bc` and `kv_store_fp8_bc` look unused in an int8 declaration but serve every shipped 27B `bf16_i8` layout (confirmed at the real type; libr3d `attn_paged_fp8_decode` and libgeneric_gfx11 `kv_store_fp8` take over without them). Declare each layout at its real cache type before any deletion.
2. **What replaces a row depends on the kernel list.** The lists name libgeneric_gfx11 before libr3d, so libr3d's hyper-connection rows are not the fallback. The 2026-12-13 comparison listed libr3d first. Compare with the shipped list minus libr3d-bc, and do not reorder the list: that displaced 40 to 49 bands on 2026-12-07.
3. **Rows that read one weight share its stored form.** Moving only some of them asks for the weight in two forms. This is why `hc_write_read_e4m3_bc` had to be restored. The sets that move together: hyper-connection read and write-read; the narrow and tiled forms of int8, IQ8R and IQR; all expert rows of one format.
4. **Ranks on different cards run one all-reduce protocol.** On the three-card layouts two XTX ranks (libr3d-bc) and one R9700 rank (libr4d) share a rendezvous object, shard table and slot layout. Upstream's libhalo form has neither our shared rendezvous nor the link-weighted shards (`RAD_AR_EXTENDED 0`; rad0017, rad0021, rad0024, rad0032, rad0033). Letting libr3d's `_host` rows take over breaks those layouts.
5. **The MoE helper is not in a declaration.** `moe_gemm_w4a8_bc`, `moe_gemm_w4a8_gemv_bc`, `gated_had_quant_fp8_bc` and `had_quant_act_fp8_bc` are helper rows. They are never dropped on declaration data.

#### Units

A = drop, B = measure against upstream then delete, C = native code (C5: kept, unreached), D = shared all-reduce. The ratio is upstream time over ours from docs/evidence/2026-12-13-rum32-d3-2-own-vs-stock (engine 2.9, other fallback rows): it orders the work and proves nothing for 2.12.

| Unit (wrapper) | Rows | Class | Becomes |
|---|---|---|---|
| ds41_elem, ds41_sparse: rows libr3d also has | 22 | A1 | rows gone; the two units stay for the rows below |
| ds41_elem (rmsnorm-rope round trip fp8 and fp4), ds41_sparse (sparse sink), ds41_ggml, ds41_ggml_mr, ggml_wmma | 17 | C5 | kept: no other XTX library has them (owner 2026-12-22: DeepSeek is deferred, keep the code only we have). They move to the optional library of KSR10 |
| h128 gqa 8 and 16 with plain bf16 cache | 7 | A2 | gone; no layout runs Glimmer with a bf16 cache |
| `gemm_i8a8_row_bc`, `gemm_iq8r_tiled_bc`, `relu2_clamped_nck_bc` | 3 | A2 | gone |
| `gemm_iq8r_multi_m16_bc`, bc_i8a8_multi_wide.h | 1 | C5 | kept with rad0109, its only caller: untested, but a likely reuse. No layout selects it today |
| logits_i8 | 1 | B1 | libr3d `logits_gemm_i8` (0.41 to 0.98); all nine layouts |
| s09_gemm_w2a8, s09_prefetch | 2 | B1 | libr3d |
| fused_quant (gate, gated and rmsnorm quantisers, not the helper's) | 7 | B2 | libr3d; `gated_quant_fp8` was 1.05 to 1.48 |
| quant_act (had_quant_act_i8g, quant_act_i8g) | 2 | B2 | libr3d; 0.21 to 2.06 and 1.15 to 1.47 |
| s09_gdn_rec, s09_gdn_scan (built only for `r4d_gdn_dims`) | 3 | B3 | libr3d; the plain update was 1.05 to 1.28 |
| moe: router, bf16 experts, bf16 gather | 3 | B4 | libr3d, and libgeneric_gfx11 for the gather (0.72 to 1.03) |
| s09_gemm_m16, s09_gemm_m64 (built only for m16's launcher) | 1 | B5 | libr3d `gemm_nt_bf16_m16_halo`; 0.46 to 1.29 |
| i8a8: narrow and tiled int8, narrow IQ8R, 128-group multi | 4 | B5 | libr3d halo forms. The narrow forms varied most: 0.40 to 4.79 and 0.49 to 2.67 |
| launcher.hip: `gemm_nt_q_iq8r_halo_tiled_bc` | 1 | B5 | already upstream's source, own card. Goes if libr3d's row covers M 65 and up at the same time |
| attn h256 gqa 6 bf16 cache, h128 gqa 4 bf16 cache | 3 | B6 | libr3d; the prefill was 0.49 to 0.74 |
| h128 gqa 4 E4M3 cache, `kv_store_fp8` | 2 | B6 | libr3d `attn_paged_fp8_decode`, libgeneric_gfx11 `kv_store_fp8` |
| attn8 h256 gqa 8 block 4 int8 | 3 | B6 | libr3d; same constraints |
| h128 gqa 16 and 8 int8 | 8 | - | bigcherry-2 has three of them (gqa 16 prefill and decode, gqa 8 decode) in node/h128-i8-upstream; the window, query-row, gqa 8 prefill and gqa 8 windowed rows follow as B6 |
| geo units h128_gqa3, gqa2w, gqa4w, h256_gqa2, qsa pair, keyed | 0 | B6 | no row of ours; linked because launchers in other r4d units name them. Each goes with the last unit that needs it: remove it, and the link (`--no-undefined`) says if one still does |
| hc_read (capped), hc_pristine | 4 | C1 | libgeneric_gfx11 if not slower, else libr3d's own r3dh_hc_read included for this card |
| nck: rows with an upstream row | 13 | B7 | libr3d |
| nck: the three rows without one | 3 | C2 | native |
| h256 gqa 6 and h128 gqa 16 split cache (prefill, decode, window) and its stores | 8 | C3 | native, below |
| moe: W4 and int8 experts, helper rows, moe_iqr | 5 | C4 | after KSR08 and KSR06, which move the shared W4 text; IQR text is codex-rum64-212's |
| kernel-shared/iqr: narrow, tiled, gated IQR | 3 | - | codex-rum64-212: the gfx1100 path loses its bc_gfx11_i8.h include there |
| had_quant_act_fp8.hip, gated_had_quant_fp8 | 2 | B8 | libr3d `had_quant_act_fp8_bf16` and `gated_had_quant_fp8_bf16`, on the helper's own replay |
| eight all-reduce units | 11 | D | one shared source, below. `ar_twoshot_8rank_exact_host` is never launched but stays: its band cut at 8193 elements keeps the XTX ranks' all-reduce instances equal to the R9700 rank's, and without it the mixed start times out |

#### M0 result (2026-12-23, run by bigcherry-2)

1,978 points, 52 of our rows (four have no other row), two passes on one 7900 XTX, build before #3523. No upstream row failed its output check. "Slower" below means by more than 3%, more than the spread of the two passes, and at least 0.1 microseconds. **This table replaces the classes above for the rows it names.** It is kernel time on drawn inputs, not served speed.

| Verdict | Rows | Numbers |
|---|---|---|
| M1 delete: upstream is slower at no point | decode h128 gqa4 bf16, h128 gqa8 windowed int8, h256 gqa6 bf16, h256 gqa8 block 4 int8; `logits_gemm_i8_bc`; `embed_attn_nck_bc`; `gdp_chunk_nck_bc`; `gemm_nt_q_iq8r_halo_tiled_bc` (identical code: all 48 kernels are in both libraries, none changed) | upstream takes 0.28 to 1.06 of our time |
| M2 keep for now, narrow where it pays: upstream is faster at most points and slower at a few launched steps | prefill h128 gqa8 windowed int8, h256 gqa8 block 4 int8; `gemm_bf16_nt_m16_bc`; `gemm_i8a8_tiled_bc`; `bc_gemm_iqr_nt_m64`; `bc_gemm_iqr_tiled`; `gated_had_quant_i8g_bc` | see "Rule and result for M2" |
| M3 keep one range, upstream takes the rest | prefill h256 gqa6 bf16: keep 34 to 1088. `had_quant_act_i8g_bc`: keep 129 and up, and every step at the widths where upstream is slower below that (1024 and 5120, to 1.07). `quant_act_fp8_nck_bc`: keep 256 and up (upstream is faster at 1024 alone; measure around it). `gated_had_quant_iq8r_bc`: keep 32 and up. `moe_gemm_mxfp4a8_nck_bc`: keep 2 to 32. `moe_gather_inv_nck_bc`: keep 1 to 256. `relu2_clamped_quant_fp8_nck_bc`: keep 33 and up. `relu2_clamped_had_quant_i8g_nck_bc`: keep whole, simpler | upstream up to 1.89, 1.47, 2.50, 1.96, 4.02, 1.41, 1.67, 2.64 of our time in the kept range |
| M4 keep: ours is faster nearly everywhere | narrow int8 and narrow IQ8R GEMM (`gemm_i8a8_nt_m16_bc`, `gemm_iq8r_nt_m16_bc`); h128 gqa4 E4M3 decode; h128 gqa8 int8 prefill and query rows; hyper-connection read (three rows); bf16, int8 experts and the expert gather; `gdp_update_nck_bc`, `gdp_gate_norm_had_quant_i8g_nck_bc`; `gated_quant_fp8_bc`; `quant_act_i8g_bc`; `rmsnorm_had_quant_iq8r_bc`; the wres read, read-and-quantise and write rows | upstream up to 4.3 and 4.5; 132; 9.9 and 4.7; 5.1; 18.8, 9.2 and 2.2; 2.4 and 1.8; 2.1; 2.3; 1.2; 1.3 |
| Measure again | h128 gqa16 int8 prefill and decode and gqa8 int8 decode (kernels replaced by #3523); `hc_write_read_e4m3_bc` (5 points, moves with the read rows, so keep); `moe_scatter_inv_nck_bc` (slower only at 2048 and 4096, to 1.20) | |
| Not measured | `gate_had_quant_i8g_bc`, `gate_had_quant_iq8r_bc` | see below |

What changes in the plan:

1. **B4 and most of B7 become class C.** Those units stay, so their shim use ends by writing them for this card, not by deleting them. The two narrow GEMM rows of B5 as well.
2. A boundary of a kept range is checked at the neighbouring steps before the constraint is narrowed. M0 has only doublings between band edges.
3. Upstream's hyper-connection read is more accurate (6.3e-3 against our 3.6e-2) but takes 3 times as long at the median. C1 therefore starts from libr3d's r3dh_hc_read, and its error bound is upstream's, not today's.
4. The gqa8 int8 rows also have the larger error (up to 3.1e-3 against 1.3e-3). A native version should reach upstream's figure.
5. The rule below decides every deletion and every narrowing in this table.

**Rule (lead, 2026-12-23; replaced on 28 December, see "Which kernel stays on the XTX").** No regression is the owner's rule. Delete a row when upstream is not slower beyond the noise at any step a configured layout launches, in decode and prefill alike, and a served run of the layouts that use the row is not slower. A slower point at a step no layout launches does not count. Where the trace cannot say what is launched, keep the row.

*How a step counts as launched.* The trace gives each row's shapes and step range for every layout at its real step size and cache type. It calls the launchers at every step of a range and does not record what serving used. The last piece of a prompt can have any length, so every step in the range counts. Noise is the larger of 1% and the spread of the two passes.

**Rule and result for M2: none of the eight goes.** Each is slower at a step that a configured layout can launch. (h128 gqa16 int8 prefill, one of the eight, moved to "measure again".)

| Row | Slower at launched steps (worst) | Layouts | Narrow to |
|---|---|---|---|
| `gemm_bf16_nt_m16_bc` | 16 only, 7 of 28 shapes (1.19) | all but NemoChonk | 9 to 16. Worth doing: upstream is faster at every shape at 1 to 8, the decode steps |
| `bc_gemm_iqr_tiled` | 4096 only, 2 of 4 shapes (1.07) | the 27B layouts with step 4096 | above 2080; upstream takes 65 to 2080 |
| `attn_prefill_h256_gqa8_bs4_i8_bc` | 34, 272, 544 (1.34) | Qwen4 | 17 to 1088 |
| `attn_prefill_h128_gqa8w_i8_bc` | 17, 34, 2176 (1.10) | Glimmer on three cards | no: the slower steps lie on both sides |
| `bc_gemm_iqr_nt_m64` | 2 to 4, and 16 at one shape (1.29) | the 27B layouts | 1 to 16; decode, so it matters |
| `gemm_i8a8_tiled_bc` | 130 to 2048, 18 points (1.31) | Qwen4, NemoChonk, Flash-Next | no: spread over the shapes |
| `gated_had_quant_i8g_bc` | 1 to 128 (1.02), 2048 and 4096 (1.14) | Qwen4, Flash-Next | no |

A narrowed row keeps its unit, so narrowing gains speed and removes no shim. It needs the same checks as a deletion for the steps it gives up, with steps between the measured ones filled in first.

**What can go now: the M1 rows, after a served run.** None is slower at a launched step. Three points of the identical-code pair differ by 1.4% to 2.3%; that is what the timer does between two copies of one kernel, so it is not a regression. It also shows that a difference below about 2.5% (its 95th percentile) should be measured again before it decides anything. Served runs needed, before and after, on the layouts that use each row:

| Row | Layouts |
|---|---|
| decode h128 gqa4 bf16, decode h256 gqa6 bf16 | qwen27b-tp3-long-q8-bf16 only |
| decode h128 gqa8 windowed int8 | glimmer15-tp3-iq8r and both Qwen4 XTX layouts |
| decode h256 gqa8 block 4 int8 | both Qwen4 XTX layouts |
| `embed_attn_nck_bc`, `gdp_chunk_nck_bc` | nemochonk-tp3-xtx |
| `gemm_nt_q_iq8r_halo_tiled_bc` | the Glimmer and 27B layouts; the code is identical, so a listing is enough |
| `logits_gemm_i8_bc` | every XTX layout; the runs above plus one Flash-Next layout |

**The two gate rows.** The bench refuses them ("dtype this kernel does not serve") although the case is right. Both rows name `r4d_shape_gate_quant_fp8` as their operand description, which says E4M3 codes; the operation writes int8. libr4d's rows have the same fault. libr3d's own rows use `r3d_shape_gate_had_quant_i8g`, which is right. Serving works because the engine supplies its own tensors. Point our two rows at a correct description, then measure them with the same bench.

Host files follow their rows: hc_layout.cpp, hc_shapes.cpp, hc_host.cpp with C1; fuse.cpp with the last fused row; layout.cpp with B5; r4d_cfg.cpp when nothing links its getters.

#### Order

1. **M0, no code.** One listing of every layout at its real cache type, wire and step, plus one timing window: each selected shape and band, our row against the first other library in the shipped order. The case list has about 2500 points (band edges and doublings between them, attention at three context depths) for about 65 rows, at shipped shapes and the local int8 Glimmer. One bench run times every library on the same case, so a pass holds both sides and a second pass gives the noise. Not covered: the all-reduce rows (one card cannot run them), and rows the bench cannot describe or draw (`attn_decode_ghq_h256_gqa8_bs4_i8_bc`, the three `gdn` rows, `gemm_i8a8_multi_m16_bc`, `prefetch_bc`, `gemm_w2a8_nt_bc`); those need a kernel-code comparison and a served check in their own PR. The gated, gate and rmsnorm int8 quantisers, `qk_norm_rope_gate_kv_store_page16_b16i8_bc` and four NemoChonk rows have no usable reference: M0 times them, and their PR checks the output. It settles classes B and C1 together, so there is one card window and not eight. Results go to `reference/shadows.toml` (status, ratio, error).
2. **A1, then A2.** No card time. Restore point: 0c3c71c01. A1 removes 22 rows and no unit: ds41_rows.cpp takes libr4d's table whole, so it lists the 17 kept rows by name and fails the build if one is missing from the table. A DeepSeek graph then takes libr3d's row for the 22; that is untested until DeepSeek is served again, and the PR says so.
3. **B1 to B8,** each only for units M0 passed. B1 first: every layout uses it.
4. **C3:** no other XTX library has a row for this cache, and every 27B `bf16_i8` layout runs it on each token.
5. **C1, C2.**
6. **D,** agreed with codex-rum64-212 because the R9700 side changes too.
7. **C4,** after KSR06 and KSR08.
8. **C5:** the 17 rows move out with KSR10, any time after A1.

A unit that fails M0 at some bands keeps only those bands: narrow its constraint, then treat it as class C.

#### C3: native split cache (bf16 keys, int8 values)

A token's row for one head is 49/32 of the head size: keys as bf16 at 0, value codes as int8 at 2 x head, one f16 scale per 32 values at 3 x head. Upstream's body reads keys through one branch (`KVP`) and values through another (`V4 | K6 | I8`) and makes the two exclusive, so no option set gives this mix. Write one unit, `attn_split_kv.hip`, that includes `libr3d/r3d_attn_decode_h256.hip` and `libr3d/r3d_attn_prefill_h256.hip` for the launch law, scratch size, merge kernels, masks and matrix helpers, and holds our own body for the two reads that differ. If both files do not compile in one unit, use two.

```
struct SplitRow<HD>:  row = HD*49/16 bytes; v = 2*HD; vs = 3*HD; group = 32

decode_body<NWARPS, HD, GQA, BS, WIN>(a, splits):
    grid, clamps, masks, query load     as upstream's body, F16, scale NOT folded into the query
    for tile in split:
        values: per (key pair, dim octet) read 8 codes at row+v+8*o, scale at row+vs+2*(o/4)
                widen as upstream's int8 leg: (code^0x80 | 0x6400) - 1152, times scale; store to LDS
        barrier
        for 16-key m-tile:
            keys: read 32 bytes per lane at row+32*frag, bf16 -> f16       (upstream's KVP leg)
            s = wmma(keys, q, s); add split-head partials through LDS at HD 256
            s *= mul; mask; softmax step; acc = wmma(values, p, acc)
    write f16 partials in upstream's scratch layout      # its merge kernels run unchanged

prefill_body: the same two reads in the prefill tile
launch: refuse unless head_dim, gqa, block_size, row bytes match; then upstream's split law and merge
store:  kv_store and fused store; codes and scales with the rounding of r4d_b16_kv.h, moved to kernel-shared
```

The scale stays out of the query because folding it cost accuracy on this cache (attn_h128_gqa16_b16.inc). The store must be byte-identical: the R9700 and saved prefixes read the same format.

*Smallest disproof:* one head, one page, 17 tokens, one value group all zero and one key row at the bf16 extremes; compare decode with exact fp64 attention and the store byte for byte. *Stop:* error above today's row at any reached shape, any spill, or slower than today's row at any reached context length. Do the 27B gqa 6 decode first and time it before writing the other forms.

#### Glimmer gqa 16 int8 decode, 9 to 16 query rows

libr3d's decode stops at 8 query rows; `attn_decode_h128_gqa16_i8_bc` (#3523) still calls the R9700 source for 9 to 16. Every Glimmer layout drafts 7 tokens, so a verify step has at most 8 rows. The wider range is reached only by a prompt chunk of 9 to 16 tokens, or by draft width 15, which no layout uses (faster on one stream, about half as fast on four). Narrow the row to 8 and let the int8 prefill row, already native, take 9 and up: this is what the graph selects without our library. Measure 9, 10 and 16 rows at 2K, 32K and 128K context in M0. If prefill is slower, record the numbers; it stops the change only if a served layout shows it. A wider native decode is written only if a layout adopts draft width 15.

#### C1: hyper-connection read

Try libgeneric_gfx11 first (it is what the layouts would select). If it is slower, build `hc_read.hip` from `libr3d/r3dh_hc_read.hip` and take the read, write-read and general rows from that one unit in one PR. Keep the register cap change only if upstream's own unit spills on gfx1100. Error bound: today's 1.5e-2 against the reference, not larger.

#### C2: NemoChonk rows without an upstream row

Build from upstream's own parts for this card: `r3d_moe_gemm_mxfp4a8` with the squared-ReLU and E4M3 quantiser as its epilogue; `r3dh_router_gemm_scatter` with sigmoid scores and the correction bias; `r3d_nemochonk_elem_bf16`'s rotated read writing both outputs. First measure the graph without them, which uses separate launches: if a decode step is not slower beyond the repeat spread, delete them instead. The small-M dot form (bc_nck_dot.h) is our own and stays.

#### C5: kept rows no layout reaches

The fused IQ8R projection moves with B5: its body is ours over the narrow int8 kernel, so if that kernel becomes libr3d's, rebuild the row on `libr3d/r3dh_gemm_i8a8.hip`, or on our own narrow kernel if M0 keeps it.

The 17 DeepSeek rows leave libr3d-bc for an optional gfx1100 library (KSR10), which keeps the shim headers for them until that work resumes. Native units then: `ggml_gemm.hip` (three units become one), `attn_sparse_sink.hip`, and the round trip built on libr3d's rmsnorm and rope parts. Proof is the recorded ds41-all fixture against the reference.

#### D: all-reduce

The algorithm text is plain loads, stores and fences; only the store-count wait differs by card. Target: `kernel-shared/ar/` holds the exact two- and three-rank host-mailbox kernels and our rendezvous and weights, compiled by libr3d-bc and libr4d-bc, with one native wait helper:

```
ar_store_fence():  gfx1100: s_waitcnt_vscnt null, 0      gfx1201: s_wait_storecnt 0
protocol = {version, sizeof(Rendezvous), slot layout, shard table rule}   # checked when ranks meet; mismatch refuses the start
```

Both libraries change in one PR; a half-moved pair must refuse to start. Then rad0021, rad0024, rad0032 and rad0033 retire from libr4d. The rows upstream serves unchanged (two-rank gather, wht6, fused rmsnorm) are considered only for layouts where every rank is an XTX.
Conditions agreed with codex-rum64-212 (2026-12-23), one PR for both libraries:

1. The R9700's all-reduce rows come from libr4d today. Before an upstream edit retires, a listing of the three-card layouts must show the R9700 rank selecting them from libr4d-bc, with the same bands as the XTX ranks.
2. The ranks compare resolved shard weights, piece counts and slot layout before the first exchange, not only the protocol version.
3. A test with one old and one new library must end in the refusal, not in a wait.
4. Real run on two 7900 XTX and the R9700 with 1, 4 and 8 requests, besides the 17-word probe.
5. No experimental all-reduce setting from GLM14 enters the shared source.

*Smallest disproof:* two processes' ranks, one from each library build, one message of 17 words with NaN and signed zero patterns. *Stop:* any differing output bit, any hang, or any all-reduce slower than today's at a served size.

#### Every PR

1. `kernel_code_compare.py OLD NEW`: A2 shows only removals, and only the named rows' kernels; A1 shows no change, since its units are still built. B the same. C and D add only the named unit's kernels, with no spill and no larger private or group segment than the kernel they replace.
2. The listing for every shipped XTX layout at its real cache type, wire and step: identical outside the named rows, no device operation served by libref, and in each listing the stored form of every weight has one tag. A has no difference at all.
3. Remove the unit's wrapper, its rows, its `KNOWN` entries and its fixture rows. A header goes with its last user. Never raise a count.
4. B, C and D: output against the exact reference no worse than today's row, and time not above today's beyond the repeat spread, on every point of M0 that names the row.
5. B, C and D: greedy text of one served layout per changed row before auto-merge. If the bytes differ from today's (allowed for B), a KLD run on that layout as well.
6. Restore point in the PR text.

Done when libr3d-bc's `KNOWN` entries are gone, apart from those owned by KSR06 and KSR08, and no line of its CMakeLists.txt names r4d-src or shim.

### RX 6900 XT gated output

The only registered row using the generated fused unit is gated_had_quant_fp8_bc. Flash-Next helper down projections take BF16 gate and up halves at width 640. Extend the native quantiser with compile-time input selection and remove the generated fused unit, its forced include and its guard entry. Preserve chain, pitches, optional Y and both SiLU and sigmoid. Keep the input-only instantiation unchanged.

    for each row and 128 columns in a wave32
        load gate and up at the same offsets in each half
        round activation(gate) times up to BF16 and optionally store Y
        transform these rounded values with FWHT128 and pack E4M3 with FP32 scale

First disprove on one row with optional Y against the installed library. Stop on any byte or scale difference, spill, PCIe error or repeatable served-shape slowdown. Compare both arms on leased GPU3 under identical limits, covering short decode through the largest helper prefill. Check retained device functions offline.

## Code Samples & Guidance

```
inventory:
  for unit in kernel components:
      hdrs  = shim headers reached by its include closure, or forced by -include
      wraps = other-card text it compiles
      if hdrs or wraps:
          reach = {(config, rank, op) : planner or recorded graph selects a row of unit}
          cost  = share of step/prefill time of those ops in a recorded profile, else unmeasured
  delete units with empty reach
  order by cost

convert(unit):
  new = first of [upstream own-card row, native launch form, own native kernel]
  records(new): no spill, private or LDS above old
  for case in shapes reached: out_new == out_old, else err(new, exact) <= err(old, exact)
  time(new) <= time(old) on every reached shape
  remove wrapper; remove header if unused; guard list (KSR06) shrinks
  compare kernel choice per rank for shipped and served configs
```

## Files

engines/radiance/shim/*, engines/radiance/components/libr3d-bc/CMakeLists.txt (wrappers: attn h256_gqa6/gqa8_bs4/geo units h128_gqa4,gqa2w,gqa4w,gqa8w,h256_gqa2/h128_gqa8/h128_gqa16/window/qsa/gqa12, quant_vit, kv_store model_bf16 and qk_norm, dense gdn s09_*, hc, ds41, collectives, fused_quant, logits_i8, moe_iqr, i8a8), libr3d-bc/native/*.rw (existing: attn h256_gqa6, gemm_8a8_prefill, gemm_i8a8, hc_bf16, moe), libr2d-bc (r3_compat.h include for had_quant, moe, fused units), libr4d-bc (r3_groups.cmake; gfx1100 and gfx1201 device passes), moe-remote (helper includes of shim)

## Validation

Per unit: byte-identical output to the shim form on the unit harness for the serving shapes (not just close), then rad-kbench --graph speed, then a card window under the lead. No auto-merge on a unit until the harness shows byte-identical.

## Effort & Risk



## Standards



## Acceptance Criteria

No wrapper in the four components includes a shim header; shim headers deleted; every row's output byte-identical to the pre-change build on the harness; speed not lower on any serving row.
- 2026-12-21T06:59:52.394935+00:00 (updated-by): Updated: section:description, section:steps, section:files, section:validation, section:acceptance-criteria

## Notes

2026-12-21 (AEDT) INVENTORY from engines/radiance/components/*/CMakeLists.txt (wrappers include bc_gfx11_compat.h unless noted). ALREADY NATIVE (no per-op conversion): libr3d-bc native/r4d_gemm_i8a8.hip.rw and r4d_gemm_8a8_prefill.h.rw (int8 GEMM, Glimmer 40% of 32K prefill), r4d_moe.hip.rw (MoE W4, Flash-Next/Qwen4), r4d_hc_bf16.hip.rw, and the attention h256_gqa6 prefill/decode launch site (O_R3NATIVE, attn_native default on; Qwen 27B). THROUGH THE SHIM, NO REWRITE: (a) libr3d-bc attention: attn_h128_gqa16 (Glimmer global prefill+decode; 11% of 32K, 34% of 128K prefill), attn_window (Glimmer sliding layers, own scalar+WMMA kernel; 5.5% of 32K), attn_h128_gqa8 (MiniCPM5-2B/Glimmer gqa8 global), attn_h256_gqa8_bs4 (Qwen4), attn_h256_gqa12 and qsa pair (Flash-Next), geo units h128_gqa4/gqa2w/gqa4w/gqa8w/h256_gqa2 (LFM/Gemma-class). (b) libr3d-bc non-attention: quant_vit/had_quant_act_fp8 and fused_quant (rmsnorm_had_quant_i8g, 6.9% of Glimmer 32K), kv_store units model_bf16 and qk_norm_rope_gate (norm/rope ~3%), dense/GDN units s09_gdn_scan and s09_gdn_rec (27B/Flash-Next linear-attention), ds41 elem/sparse/ggml/ggml_mr/ggml_wmma, logits_i8 (Glimmer head), moe_iqr, collective units (all-reduce, 40% of Glimmer 32K; asm-only conversion rule, no WMMA), hc units. (c) libr2d-bc: had_quant_act_fp8, moe unit and fused unit via -include r3_compat.h (gfx10.3 cards). (d) libr4d-bc: shim/r3_groups.cmake and device passes for gfx1100/gfx1201 (IQR GEMM/embed/vocab rows are owned bc_ sources). (e) moe-remote: helper includes shim for bc_helper_config only. Profile shares exist only for Glimmer here (glimmer 32K/128K profiles); the 27B, Flash-Next and Qwen4 shares are not in hand: take them from their current profile-ops runs before ordering steps 3-4. ORDER: 1 Glimmer attention (global then window), 2 fused quant and kv_store (check for gfx12-only instructions first, since no WMMA there), 3 Qwen4/Flash-Next attention (same launch-site pattern), 4 GDN and ds41 WMMA units by share.

2026-12-21 (AEDT) step 1, Glimmer global int8 prefill: done on the harness. The exact native form (O_R3EXACT: add-after accumulate, key-order row sum, CONTIG k order) is byte-identical to the shim on every case and takes 35.4 ms against 76.9 ms at q2048/ctx131072. Plain native (lossy by rounding) was not taken. The sliding-window row stays on the shim: the prefill kernel with a window floor is a different algorithm and cannot be exact. Serving check pending. Evidence: docs/evidence/2026-12-21-glm11-exact-native-attention. Next: an exact native form of the window kernel.

2026-12-22 (AEDT) window row, serving check S3 (two 7900 XTX, Glimmer IQ8R TP2, int8 KV): PASS. Greedy text, tokens and logprobs identical to the shim build on all 5 prompts (up to 110526 tokens); prefill 32K 1616 to 1649 tok/s, 128K 1731 to 1764 tok/s; 260K session 217.3 to 213.6 s; 0 GPU fault lines. About 2 % at serving level. Evidence: docs/evidence/2026-12-21-glm11-exact-native-window.

2026-12-22 00:25 (AEDT) perf reading, Gate E PASS on installed release bc-radiance 2110.3.0 (has no native window row), layout glimmer15-tp2-xtx-iq8r: decode 248.0 tok/s, prefill at about 1K tokens 1764 tok/s; load easy 253.9 tok/s at 1 stream and 528.8 at 8, real 118.2 and 273.6; repeat 4/4, 0 failed. Same run for comparison: Qwen4 TP2 IQ8R decode 251.9, prefill 5933; 27B TP3 Q8 decode 219.7, prefill 2721; Flash-Next 4 GPU decode 149.9, prefill 3867.

2026-12-22 (AEDT) recorded from window Q2 (2026-12-21, two 7900 XTX, stock power, int8 KV, corpus of 146329 positions, reference = the shim build): the run-to-run floor is 0; the native global-attention build of that window scores KLD mean 0.002980, median 0.000369, p99 0.02653, p99.9 0.10926, top-1 agreement 98.20%, perplexity ratio 0.999926. It is non-zero, so that build was not the exact form; the exact form that shipped is byte-identical to the shim. The 56 GB reference was deleted after this note.

2026-12-22 (AEDT) gqa-8 global int8 prefill (the eight-head rows of a three-rank split) takes the exact native form: byte-identical to the shim on the unit harness, q2048/ctx131072 38.95 to 19.17 ms, q2048/ctx32768 10.69 to 4.92 ms, no spill. Evidence: docs/evidence/2026-12-22-glm11-exact-gqa8. Three-card engine check queued. Beside it, GLM10's pipelined prefill on the same three-card layout (same build, pipeline off to on): 32K 1761 to 2198 tok/s, 128K 1387 to 1487 tok/s. Not covered: bf16 KV, gqa-8 decode rows, attn_prefill_h128_gqa8w.

RX 6900 XT gated output passed 216 paired byte checks and 54 timing heights at 272 W / 2000 MHz on GPU3. Median launch time fell 3.9–29.1%. Four group-32 kernels retain identical instructions after isolating the shared rotation. See docs/evidence/2026-12-23-glm11-gfx1030-gated. The generated MoE unit remains.

2026-12-23 ~19:00 (AEDT) RESUME POINT (bigcherry-2, paused for the riser swap).
- Glimmer TP3 Gate E slowdown (lead): 2120.6.4 and 2120.8.3 have identical GPU code in every kernel library (kernel_code_compare). Gate E history: TP3 1k prefill has ranged 2246-2572 tok/s over 20 releases, so 8.0's 2264 is inside it and 6.4's 2572 is the high end. Controlled A/B cut off after its first arm only: 6.4 build 1k 2566, 33k 2580, real8 330.6 (Gate E had 350.1 for 6.4, 324.5 for 8.0). Rerun <tmp>/bigcherry/h128-card/tp3/run.sh under gpu0,gpu1,gpu2 (four starts).
- iq8r own-rows mismatch: stale record (#3432 changed M=64 bytes); 2.12.0 and 2.12.1 identical. codex-rum64-212 re-records.
- M1 deletion (eight rows) and the int8 re-measure: branch node/libr3d-bc-m1, held until the 2.12.1 bump merges; then card declaration check, then PR.
- IQ8R native kernel (not passing its stop rule): branch node/glm11-iq8r-native.
- Next after the above: fork-kernel review (branches fetched in <tmp>/bigcherry/forks/repo.git), statuses into the #3584 table.

2026-12-23 ~20:00 (AEDT) VERDICT, glimmer15-tp3-iq8r Gate E slowdown (2120.8.0/8.3 against 2120.6.4: 1k prefill 2572 -> 2264/2297, 8 realistic sessions 350 -> 325/324): NOT a regression.
- Every kernel library of 2120.6.4 and 2120.8.3 has identical GPU code (kernel_code_compare).
- One session on the three cards, a 2120.6.4 build (three starts) against 2120.8.3 (two starts), median tok/s: 1k prefill 2327/2308/2295 against 2301/2289; 33k 2442/2358/2355 against 2362/2357; Gate E load real8 324.4/327.3/325.1 against 327.5/325.7; real1 127.1/127.2/127.1 against 127.5/127.7. No failures.
- 2120.6.4 does not reproduce its own Gate E figures; it gave 2566 1k once before a reboot, so one start moves as much as the reported drop. Over 20 recorded releases this layout's 1k prefill ranges 2246-2572.

2026-12-26 (AEDT), bigcherry-3: **the M2 rule keeps slow rows; take speed first.** Found on Qwen4 (RSC46): M2 kept `attn_prefill_h256_gqa8_bs4_i8_bc` for steps of 34, 272 and 544, while upstream needs 0.35 to 0.49 of our time from 1,024 up, where a long prompt spends its time. The rule counts a slower step the same however rare it is. Proposed rule, for the lead to confirm: choose by time over the steps a layout really runs, and split the range where both sides win. "No regression" is then judged on the served run. M0 read again with that eye, rows still on main:

| Row | Where upstream is faster (M0) | Production layout | Worth |
|---|---|---|---|
| `attn_prefill_h256_gqa8_bs4_i8_bc`, `attn_decode_ghq_h256_gqa8_bs4_i8_bc` | large steps, 2 to 2.7 times | Qwen4 | being served now (RSC46, arm U) |
| `hc_write_read_e4m3_bc` | 1 and 4 rows: 44 to 27, 46 to 37 us | Qwen4, 79 places a pass | up to about 0.7 ms of a 10.5 ms step at 4 rows, if decode issues it |
| `hc_read_e4m3_general_bc` | 1 to 8 rows: 39 to 24, 51 to 30, 121 to 43 us; ours is 4 times faster at 1,024 up | Qwen4 | unknown: a graph lists it as a candidate, `hc_read_e4m3_bc` may win every band |
| `had_quant_act_i8g_bc`, `gated_had_quant_i8g_bc` | 1 to 8 rows at some widths, 1 to 6 us a launch | Qwen4 | small |
| `attn_window_h128_gqa16_i8kv_bc` | large steps, 0.85 | none: Glimmer now uses the 16/8 cache, whose rows upstream does not have | none |

Limits: M0 ran on 2.12.1 and timed the hc rows against libgeneric; 2.13's libr3d has its own `hc_read_e4m3` and `hc_write_read_e4m3`, never timed here. The 0.7 ms is places times the difference of one launch, not a measurement. A row with a weight layout can only share a range with upstream's if both store the weight in the same bytes; otherwise it is all or nothing.

Next, after RSC46's arm U, in this order:
1. Card-free: from a decode trace or the resolved graph, which hc row Qwen4 issues at 1 to 8 rows, and whether both libraries store the hc weights alike.
2. One XTX, one short window: the hc rows of libr3d 2.13 against ours at 1, 2, 4, 8, 16, 64 and 2,048 rows, time and error.
3. If either row is faster beyond the spread at some row count: a served A B B A on Qwen4 with each row where it wins.

2026-12-26, rule confirmed by the lead (replaced on 28 December): choose by time over the steps a layout really runs, split a range where both sides win, judge 'no regression' on the served run. A kept shim row that is slow anywhere still needs its native replacement noted here.

**Step 1 of the hc check, done without cards. It corrects the table above.** From the graph of a production Qwen4 start on two XTX (`issued` is set only when a step really ran the operation):

| Row | Places a pass | Issued | Result |
|---|---|---|---|
| `hc_write_read_e4m3_bc` | 79 | **no** | two cards use the all-reduce that also writes (`ar_hc_write_host`), so the fused read never runs. The 0.7 ms above does not exist here |
| `hc_read_e4m3_general_bc` | 1 | yes | 15 to 78 us a step at 1 to 8 rows, small, but any gain counts: take it with the next change to this row |
| `hc_read_e4m3_bc` | 80 | yes | about 24 us a launch at 1 to 8 rows, so about 1.9 ms of a 10.5 ms step; 884 us at 2,048 rows, about 71 ms for each 2,048 prompt tokens |

The third row is the one that matters, and its 'kept-faster' is not proven: M0 timed it against libgeneric only. libr3d 2.13 has its own native `hc_read_e4m3` (`r3dh_hc_read.hip`, with the int8 twin Qwen4 needs) which accepts the same shape and was never timed here. Ours has also the larger error, up to 4.1e-2 against 2e-3 to 1.2e-2 for libgeneric.

**Weights:** both libraries take the row geometry from one header (`kernelcommon/rad_gpu_hc_fp8.h`), so the bytes should be equal, but the layouts have different names (`r4d.hc.e4m3.*` and `halo.hc.e4m3.*`). Replacing all our rows needs nothing more. Sharing a range between the two needs one common layout name first.

**Step 2 is now one question:** on one XTX, libr3d 2.13's `hc_read_e4m3` against `hc_read_e4m3_bc` at 1, 2, 4, 8, 16, 64, 512 and 2,048 rows, n 2048, hc 4, lowrank 256, inject 1, rotated int8 twin; time and error. A few minutes, after Qwen4. If upstream's is faster over Qwen4's steps, the three hc e4m3 rows leave together after a served A B B A. If it is slower, the shim row stays and its native replacement starts from `r3dh_hc_read.hip`.

2026-12-26, step 2 of the hc check done (one 7900 XTX, order ours, libr3d, ours, libr3d; passes agree within 1 %; every output passed its check). libr3d 2.13's `hc_read_e4m3` against `hc_read_e4m3_bc`, Qwen4's shape:

| Rows | ours us | libr3d us | libr3d / ours |
|---:|---:|---:|---:|
| 1 | 23.5 | 17.5 | 0.75 |
| 4 | 24.2 | 21.8 | 0.90 |
| 8 | 25.9 | 25.3 | 0.98 |
| 16 | 30.8 | 26.5 | 0.86 |
| 32 | 49.8 | 50.8 | 1.02 |
| 64 | 94.3 | 66.5 | 0.71 |
| 128 | 89.5 | 133.3 | **1.49** |
| 256 | 154.2 | 151.2 | 0.98 |
| 512 | 273.3 | 187.6 | 0.69 |
| 1,024 | 474.4 | 258.1 | 0.54 |
| 2,048 | 901.3 | 520.5 | 0.58 |

`hc_read_e4m3_general_bc` (one place a pass) loses at every size, 0.19 to 0.94. The error is the same on both sides (1.0e-2 to 1.5e-2), so the accuracy remark above does not hold against libr3d. Times 80 places: about 0.2 ms a step at one client, 0.35 ms at four, nothing at eight, and 30 ms for each 2,048 prompt tokens, about 0.5 s of a cold 32K. These are kernel times, not served speed. The loss at 128 rows is about 3.5 ms, once in a prompt whose last piece has about that length.

**Removing our rows does not select libr3d's.** The first build for the served run (arm V) only dropped the three rows. Its start gave all hc bands to `libgeneric_gfx11`, which every XTX layout lists before libr3d, and that row takes 1.06 to 4.5 times our time. It was not timed. The list is not reordered (wrong Qwen4 output on 2026-12-07, finding 2 above).

Next, C1 as designed: libr3d-bc compiles `libr3d/r3dh_hc_read.hip` itself, without a shim header, and serves two rows from it: `hc_read_e4m3_bc` with upstream's general constraints, which also covers `hc_read_e4m3_general_bc`, and `hc_write_read_e4m3_bc`. No layout changes. First check: same time and output as libr3d's own row in the kernel bench. Then the served run against the build without the two int8 attention rows, judged on first tokens and the median gap between updates, with a cold 128-token prompt because of the 128-row point.

2026-12-26, bench: built this way, both rows equal libr3d's in output and in time (within 0.7 %) at every size from 1 to 2,048 rows, one XTX, order a b b a. Without cards: in the Qwen4 layouts only the gated-residual reads change rows.

**C1 result, 2026-12-26:** the served run passes (W U U W, figures in RSC46): median gap -0.6 %, cold 32K prompt 8.60 against 9.32 s, no faults. PR #3835 lands it after a second review.

2026-12-26 (AEDT), bigcherry-3: **order for the owner's Glimmer focus.** The rows of ours that production Glimmer (two XTX, 16/8) selects, from a start log of 2130.1.0, `layouts/radiance/graphs.json` and the row tables on main (the logits and tiled IQ8R rows are gone already). These come before other models' rows:

| Order | Rows | Why here | What to do |
|---:|---|---|---|
| 1 | prefill, decode and window attention at 16/8 (`attn_*_h128_gqa16_b16i8*_bc`) | all 52 layers; attention was about 35 % of a 128K prompt (GLM10's profile, older build) | GLM15 step 2: `libr3d`'s own units with the packed rules of #3821. The three shim rows leave. The int8 window row follows when no layout or test needs it |
| 2 | `gemm_iq8r_nt_m16_bc` | every product with up to 64 rows, so every decode step. Upstream's row took up to 4.5 times as long (M0), so deleting it is no way out | native kernel. A first version is on `node/glm11-iq8r-native` and did not pass its stop rule; read why before writing a second |
| 3 | `gated_had_quant_iq8r_bc`, `rmsnorm_had_quant_iq8r_bc` | up to 2,048 rows, each layer | M0: ours is faster from 32 rows for the first and nearly everywhere for the second. Native text, same split |
| 4 | `gemm_bf16_nt_m16_bc`, `gemm_w2a8_nt_bc`, `prefetch_bc` | small shares | B1 and B5 above; the first is narrowed to 9 to 16 rows |
| 5 | `ar_oneshot_2rank_exact_host`, `ar_gather_2rank_host` | about 30 % of a prompt (GLM10) | class D, one source for both cards; agree with the owner of the R9700 side |

Rule for each: chosen by time over the steps the layout runs, one PR a unit, and a start of the production layout before the old row leaves. No new unit goes through the shim: the 16/8 rows for three cards (GLM15 step 3) use `libr3d`'s and `libr4d`'s own sources.

### GLM11 order 3 and GLM15 step 7

**Order.** Bench the local junction first. The native XTX conversion is cleanup unless a paired measurement proves a saving. No engine or layout change in the bench PR. Use experimental libraries only.

**What the shim costs.** In the gfx1100 object of GLM15 B (38ca7952), the unchained group-256 gate (activation 0) has 24 static wait instructions, 46 VGPRs and zero LDS bytes. The upstream XTX gate has 36, 31 and zero. At 1,024 threads, BF16 weights and no residual input, the ordinary group-256 norm has 34 waits, 37 VGPRs and 128 bytes of static LDS against 61, 34 and 128 for the 32-wave XTX row. The latter also stages a BF16 row in dynamic LDS (2n bytes). All four have zero register spills and no matrix instructions to emulate. Counts are static across branches, not elapsed time. No separate shim penalty identified.

[M0 points](../../../evidence/2026-12-23-glm11-m0/points.tsv) show the upstream gate losing from 32 rows. Its one workgroup per 256 columns increases dispatch work compared with grouping waves. The XTX norm prefetches up to 8,192 columns and stages the row. Compare those choices individually before attributing the loss to either. Reuse the 256-lane sum order and 128-column rotation. Keep the existing launch geometry as the control, including the narrow aligned norm path. The upstream gated row lacks chaining and requires contiguous codes and scales.

**Junction bench.** Start with the arithmetic of `sandwich_iq8r_row_lds` in `r4d_fused_quant.hip`. Use one native source with compile-time device paths on gfx1100 and gfx1201. Leave the collective untouched. Benchmark the same completed BF16 sum and initial residual through the three current local launches and through one launch. Restore inputs outside timing.

```text
one workgroup per row, width from operands, reject unsupported LDS size
stage finished sum, synchronize, reduce squares in the existing order
post = bf16(post_norm(sum, post_weight, post_eps, weight_offset))
residual = bf16(residual + post)
write residual and stage it, synchronize before the second reduction
y = bf16(pre_norm(residual, weight, eps, weight_offset))
write optional unrotated y, rotate each 128 of y independently
share one scale across the two halves, emit signed codes and scale
```

Check bytes before timing on both cards. Include residual, optional BF16 output, codes and scales. Exercise 1, 8, 32, 64 and 2,048 rows, multiple widths including 6,656, padding canaries, zeros, all-zero groups, rounding ties, both weight types and distinct epsilons. Respect existing alias rules and invalid shape responses. At 1, 8, 32 and 64 time paired launches in both orders. No engine work unless 104 times the saving on the slower card reaches 1% of the matching step. Report the actual eligible junction count separately. Apply GLM15 step 7 for any subsequent integration.

**XTX cleanup.** Replace only the two IQ8R entry points, one unit per PR. Keep both chain-2 forms, including the gated row at small M. Test the same bytes against today's XTX rows, with both activations, optional residual and output, padded strides, zero-valued rows, empty input refusal, and both sides of each launch threshold through 2,048. Compare chained and ordinary issuance with the same pins. Keep the previous row on any loss at a served size. Require a production start and issued row evidence before removal. Other users of the fused unit keep their source.

**Order 3 bench correction.** Require chain 2 in the new row from its first build. Identify the control rows for each device from a three-card start log or device graph. Time the entire chained run from the preceding linear operation through the three local launches to the next linear operation, then replace only the middle three by the local junction. Use the same pins. The 1% step threshold applies to this whole-run difference. Report unchained timings separately for diagnosis only. Distribute rows across workgroups as the current norm does, with each workgroup processing successive rows when the grid is capped. One workgroup handles one row at a time. Native XTX cleanup follows GLM15 step 6.

**Order 3 result.** The chained benchmark in #3873 matched output bytes on both cards. At 8, 32 and 64 rows, 104 junctions saved −56, 78 and −42 µs per step against the required 240, 420 and 630 µs. Stop here without engine integration.

**From the unmerged branches, 27 December.** Findings that were only on branches:

- IQ8R rows, 33 to 47: the measured native kernel uses the same split, waves and padding as today's row at 33 and 40 rows, but two and four shapes were slower in every round. The [first timings and load-order variants](../../../evidence/2026-12-23-glm11-iq8r-native/README.md) are now on main. The steady bench of 27 December decides per shape and replaces these figures where they differ.
- The full 128 x 128 kernel for the wide feed-forward product uses 196 registers and no scratch on gfx1100. Capping it at 192 spilled five; splitting the weight reads spilled 17. Both stopped at the instruction check.
- Two trials for wider products stopped at the instruction check. Moving the scales and shortening the input lifetime raised the three-tile kernel from 193 registers to 209 and 233. Reading the next weight tile early raised the loop from 16 to 20 loads.
- Upstream's libr3d `gated_had_quant_iq8r` does not chain in 2.13. Small steps stay with our row, which has chain 2.
- The native gated quantiser gave equal bytes, was slower below 512 rows and faster at most points above. GLM15 step 6e tried it from 512 rows; parked, as no served gain showed.
- The local junction saved time at 32 rows only (first bench, with a fixed threshold that no longer applies). GLM16 step 4 takes it up at 17 to 48 rows.
- From GLM15 (closed 27 December): window attention at 16/8 for 9 to 63 rows (gqa 16, XTX) still runs the shim row. The native row took 0.33 against 0.12 ms at 9 rows and 0.39 against 0.16 ms at 16, at 65,536 tokens. It needs a native row for small steps before the shim can go. GLM15 step 5, the remaining shim rows of this model, is the table above.
- Do not profile a served start with rocprofv3: a 2K prompt stalled a copy queue on both XTX cards.

The thresholds in "GLM11 order 3" (1 % of a step, 2 % loss) are history. The owner's rule holds: any repeatable gain ships, a loss is left out of the range.

**Closed branches, 27 December.** #3867 (native row at 48 to 64 rows) and #3881 (33 to 64 rows, contains #3867) are closed without merging. Their last commit is `9a3330395`. GitHub keeps it: `git fetch origin refs/pull/3881/head`. The first timings showed shapes that were slower in every round. The steady bench still decides per shape with the libraries already built; if shapes win, their row goes on a new branch from main, limited to those shapes.

**IQ8R at 17 to 32 rows, measured on one XTX, 27 December.** The native two-tile kernel against today's row, both chained, both orders, at 17, 20, 24, 28 and 32 rows. The full table and the source are in the closed #3900 (`git fetch origin refs/pull/3900/head`, commit `4cffe9989`). The kernel for 33 to 64 rows is the same file as in #3881.

| Product, N x K | Time against today's row | Reading |
|---|---|---|
| 6656 x 1024, 5120 x 1536, 5120 x 2304, 6656 x 2048 | 0.92 to 0.97 | faster at all stable points |
| 5120 x 6656 | 0.95 to 0.97 | faster at all five |
| 14848 x 6656, 19968 x 6656 | 0.97 to 0.99 | faster at all stable points |
| 1024 x 6656 | 0.95 | faster at 28 and 32 rows, unstable below |
| 3072 x 5120, 6144 x 5120 | 1.09 to 1.13 | slower |
| 6656 x 7424, 6656 x 9984 | 1.07 to 1.12 | slower |
| 128 x 6656, 256 x 5120, 13312 x 5120 | 0.99 to 1.02 | no gain |
| 2048 x 6656 | unstable | repeat |

Next, when a branch place is free: a rule on M, N, K and alignment, tested on shapes that did not help to choose it, then one PR for XTX decode together with the shapes that win the steady bench at 33 to 64 rows. The rule must not list model shapes.

2026-12-27, this item is the removal of the shim headers only. The guard list (`tools/tests/release/test_kernel_library_boundaries.py`) names what is left. The IQ8R kernel for 17 to 64 rows is sought for speed and is now step 5 of [GLM16](../../completed/run-glimmer-tp3/GLM16.md).

### Native XTX packed decode, row 23 (28 December)

For H256 GQA6 page 16, generate a native XTX reader of the existing 784-byte cache row. Read explicit splits in both scratch and launch, otherwise apply the template's own split rule. Scale after accumulation. The [comparison](../../../evidence/2026-12-28-glm11-packed-gqa6/README.md) covers the two-wave and four-wave chained and direct forms. All 7,825 prior symbols match. Mean absolute error over 1,000 cases fell 3.7%, overall maximum unchanged. One causal input (q=2, context 16) had a higher peak, 0.00330202 to 0.00465313.

At q=1/4/8 and 2K/16K/128K, the reader took 27.6–48.5% less device time in both orders. No short-context serving gain was demonstrated. The three-card 27B layout answered correctly and reused 7,552 of 7,574 tokens in each arm. At one client, ms/step went from 23.453 and 27.497 to 23.466 and 27.601, with tok/s from 113.70 and 273.83 to 113.64 and 272.79. At four clients, ms/step went from 29.849 and 35.242 to 30.244 and 35.199, with tok/s from 263.89 and 387.42 to 258.45 and 387.89. The first four-client pair took 130 and 131 steps. Row 22 prefill stays on the previous implementation.

### Native XTX packed prefill, row 22 (28 December)

Use the 24-wave, 48-token tile with the XTX's 48 workgroup processors in both split calculations and scratch sizing, retaining dynamic prefill splitting. The [31 checks and timings](../../../evidence/2026-12-28-glm11-prefill-gqa6/README.md) include mixed steps, reduced scratch and no scratch. Peak absolute error stayed at 0.00348267. The scratch bound grew from 38,043,648 to 66,576,384 bytes per XTX. Both three-card starts still held 930,752 tokens per rank and returned all expected answers.

The five isolated cases took 24–55% less time in both orders. At the exact cached return shape (48 queries at 122,032 tokens) device time fell from 876/881 to 539/536 microseconds. No serving gain was demonstrated. Cold first tokens took 60.329 and 60.306 s. All three client return times rose (94.13/86.41/78.99 to 103.20/87.20/90.46 ms), with overlapping ranges and rounded engine times of 0.08/0.07/0.07 vs 0.07/0.07/0.07 s. Recheck every remaining caller before removing the old unit.

### RDNA3 comparison on 2130.7.0 (28 December)

The [unit inventory](../../../evidence/2026-12-28-glm11-upstream/coverage.md) and [timings in both orders](../../../evidence/2026-12-28-glm11-upstream/README.md) supersede the December 23 screen for the rows below. Keep the library order. The generic library is faster on three of the prompt operations that change if the two upstream libraries trade places.

| Original libr3d-bc indices | Candidate |
|---|---|
| 15, 17, 27, 35–37, 43, 44, 46, 52, 58–60, 70, 71 | Use upstream. Check short Glimmer BF16 products, Qwen4 prefetch chaining and DFlash acceptance in the combined serving comparison. |
| 47 | Register libr3d's own BF16 HC implementation before the generic one. |
| 0, 2, 7, 9, 26, 38 | Keep sorted MXFP4, inverse gather through 256 rows, ReLU FP8 from 64, activation FP8 from 256, Hadamard INT8 from 129 and gated IQ8R from 17. |
| 5, 14, 16, 21, 24, 40, 48–51, 53 | Keep. The deployed split rule and scratch matter for row 21. Rows 48–49 already use upstream code. |

The 27B control agreed at all 8,240 scored positions, but disabled drafting. With drafting enabled the graph shows group-128 IQR only on the draft. The tiled product error rose on those inputs. Check the draft's acceptance and the verifier output in serving. Measure the combined changes once per affected production layout in A B B A order. Separate them only on a repeatable regression.

**The table above describes the first candidate.** After the [paired serving checks](../../../evidence/2026-12-28-glm11-upstream/README.md), use upstream for 15, 17, 27, 35–37, 43, 44, 52, 58–60, 70 and 71. Keep the upstream HC implementation at 47 and the proposed limits on 2 and 26. Keep 0, 7, 9, 38 and 46 over their original ranges. Chained prefetch recovered Qwen4 solo step time (11.20 ms). Restoring the small gated IQ8R calls brought Glimmer back to 64 steps from 68. The 27B draft with both changes accepted 156 tokens over 95 steps on one client, against 155–159 over 97, with 752 extra cache tokens. At eight clients a single late request affected both versions. The final 64-row library gave NemoChonk 636/602 against 624/621 tokens/s at eight clients. The two orders disagree, so keep the original MoE rows as a group. GLM11 stays open for the native rewrites.

2026-12-28: set aside for later by the owner. The faster kernels stay on the compatibility headers and none is rewritten for the RX 7900 XTX. The reason for each unit is in Steps. Acceptance criteria unchanged.

29 December 2026: to be checked again against the kernels of Radiance 2.14.0 once RUM79 has landed.

## Taken over on 28 December 2026: ideas for the W4 row kernel (RUM51)

This adds no step and no condition to the work above. Use it when the 4-bit expert unit is rewritten.

- **Try, in this order:** a bench on each card first (gate and up 1280 x 2560, down 2560 x 640, 1, 4 and 8 live rows, output hashes). The fast tile grid addressed directly, without a division for each block. Round counts fixed from K and the wave size: one round for down, three for gate and up. Copying the activation beside the expert lookup, with one barrier. Separate shapes for gate/up and down, then down kept in registers. Expert-local interleaving only if captured routes repeat experts.
- **Gates:** equal bits, no row count and no card slower, one engine A/B for a batch of changes.
- **Closed, do not repeat:** a persistent grid, recorded passes for each size, a work list on the card, a hardware stream wait, a light polling front.

## Change Log

- 2026-12-21T06:59:33.502703+00:00 (created-by): Created by bigcherry-2
- 2026-12-21T07:00:06.526486+00:00 (updated-by): Updated: section:notes
- 2026-12-21T09:07:55.164076+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:13:34.689109+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:25:37.352239+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:27:06.739168+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples
- 2026-12-22T20:42:44.228333+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T00:00:55.163898+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T00:17:36.739257+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T00:37:58.471338+00:00 (updated-by): Updated: section:notes
- 2026-12-23T07:54:11.358162+00:00 (updated-by): Updated: section:notes
- 2026-12-23T08:42:23.068226+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:13:00.713738+00:00 (updated-by): Updated: section:steps
- 2026-12-25T23:32:48.093219+00:00 (updated-by): Updated: section:notes
- 2026-12-25T23:43:14.002276+00:00 (updated-by): Updated: section:notes
- 2026-12-25T23:57:32.980087+00:00 (updated-by): Updated: section:notes
- 2026-12-26T14:30:57.370797+00:00 (updated-by): Updated: section:notes
- 2026-12-26T14:34:10.687260+00:00 (updated-by): Updated: section:notes
- 2026-12-26T16:19:34.776764+00:00 (updated-by): Updated: section:notes
- 2026-12-27T19:08:56.463431+00:00 (updated-by): Updated: section:steps
- 2026-12-27T19:47:06.196609+00:00 (updated-by): Updated: section:steps
- 2026-12-27T20:10:02.879300+00:00 (updated-by): Updated: section:steps
- 2026-12-27T23:08:43.839920+00:00 (updated-by): Updated: section:notes
- 2026-12-28T00:48:16.447267+00:00 (updated-by): Updated: section:notes
- 2026-12-28T02:45:31.850568+00:00 (updated-by): Updated: section:notes
- 2026-12-28T03:08:37.638415+00:00 (updated-by): Updated: section:steps
- 2026-12-28T04:23:05.056396+00:00 (updated-by): Updated: section:notes
- 2026-12-28T05:58:32.378478+00:00 (updated-by): Updated: section:notes
- 2026-12-28T07:01:51.816318+00:00 (updated-by): Updated: section:notes
- 2026-12-28T08:15:38.468234+00:00 (updated-by): Updated: section:steps
- 2026-12-28T08:36:40.666340+00:00 (updated-by): Updated: section:steps
- 2026-12-28T11:53:46.914412+00:00 (updated-by): Updated: order=4

## Reviews

- RV9877
- 2026-12-28T11:58:00.587302+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-28T11:58:35.677261+00:00 (updated-by): Updated: section:steps
- 2026-12-28T23:40:36.582239+00:00 (updated-by): Updated: order=12
- 2026-12-29T01:10:43.618210+00:00 (updated-by): Updated: section:notes
- 2026-12-29T01:10:58.794386+00:00 (updated-by): Updated: section:notes
- 2026-12-29T10:24:20.879958+00:00 (updated-by): Updated: order=14, section:notes
